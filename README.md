# Mini Inference Platform

一个用于验证 LLM 推理服务调度策略的迷你实验平台。项目重点关注 prefix caching、prefix-aware routing、chunked prefill，以及 PD-inspired prefill/decode 隔离等推理服务优化思路。

当前代码以 Python 脚本为主，既可以做纯路由模拟，也可以连接本地 vLLM OpenAI-compatible 服务进行在线实验。

## 功能概览

- Prefix-aware routing：根据 worker 的 prefix cache 命中情况和粗略负载选择 worker。
- Baseline routing：提供 round-robin 和 least-loaded 策略用于对比。
- PD-inspired split：按 prompt token 阈值将长 prompt 路由到 prefill worker，将短请求路由到 decode-sensitive worker。
- vLLM benchmark：对比 prefix caching 和 chunked prefill 配置下的吞吐、延迟表现。
- Online routing：通过 HTTP 请求本地 vLLM worker，记录真实请求延迟和路由结果。
- CSV analysis：对实验输出做简单汇总分析。

## 项目结构

```text
mini_platform/
  request.py              # 请求结构、prefix id、token 统计
  router.py               # 路由策略实现
  worker.py               # worker 状态
  stats.py                # 均值、百分位等统计工具

workloads/
  prefix_routing.py       # prefix cache / routing 实验 workload
  pd_split.py             # PD split 实验 workload

scripts/
  simulate/               # 不启动模型，仅模拟路由决策
  bench/                  # 单进程 vLLM benchmark
  online/                 # 连接本地 vLLM worker 的在线实验
  launch/                 # 启动两个 vLLM worker 的示例脚本
  analyze/                # CSV 结果分析脚本
```

## 环境准备

建议使用 Python 3.10+ 和独立虚拟环境。

```bash
python -m venv .venv
source .venv/bin/activate
pip install transformers requests vllm
```

默认模型是：

```text
Qwen/Qwen2.5-0.5B-Instruct
```

首次运行会从 Hugging Face 下载 tokenizer 或模型权重。在线实验和 vLLM benchmark 需要可用 GPU；纯模拟脚本只需要 tokenizer。

## 快速开始：路由模拟

Prefix routing 模拟：

```bash
python scripts/simulate/simulate_prefix_router.py
```

输出默认保存到：

```text
results/simulate/prefix_router_results.csv
```

PD-inspired split 模拟：

```bash
python scripts/simulate/simulate_pd_split.py
```

可以调整长 prompt 阈值：

```bash
python scripts/simulate/simulate_pd_split.py --threshold 1024
```

输出默认保存到：

```text
results/simulate/pd_split_results.csv
```

## vLLM Benchmark

Prefix caching benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_prefix_cache.py
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_prefix_cache.py --enable-prefix-caching
```

分析结果：

```bash
python scripts/analyze/analyze_prefix_cache.py
```

Chunked prefill benchmark：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_chunked_prefill.py
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_chunked_prefill.py \
  --enable-chunked-prefill \
  --max-num-batched-tokens 1024
```

也可以同时打开 prefix caching：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/bench/bench_chunked_prefill.py \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 1024
```

## 在线实验

在线实验默认访问两个本地 vLLM worker：

- `worker_0`: `http://localhost:8000/v1/completions`
- `worker_1`: `http://localhost:8001/v1/completions`

示例启动脚本位于 `scripts/launch/`。这些脚本默认激活 `~/projects/vllm-demo/bin/activate`。

启动 APC worker：

```bash
bash scripts/launch/launch_worker0_apc.sh
bash scripts/launch/launch_worker1_apc.sh
```

启动 APC + chunked prefill worker：

```bash
bash scripts/launch/launch_worker0_apc_chunked.sh
bash scripts/launch/launch_worker1_apc_chunked.sh
```

运行 prefix routing 在线实验：

```bash
python scripts/online/route_online_prefix_requests.py --policy both
```

可选并发：

```bash
python scripts/online/route_online_prefix_requests.py \
  --policy both \
  --concurrency 4 \
  --backend-config apc_only
```

运行 PD-inspired split 在线实验：

```bash
python scripts/online/route_online_pd_split.py --policy both
```

## 结果文件

脚本默认会在 `results/` 下生成 CSV 文件：

```text
results/
  simulate/
  bench/
  online/
```

常用分析命令：

```bash
python scripts/analyze/analyze_prefix_cache.py
python scripts/analyze/analyze_pd_split.py
```

`analyze_pd_split.py` 默认读取 `results/simulate/pd_split_results.csv`，也可以指定输入：

```bash
python scripts/analyze/analyze_pd_split.py --input results/simulate/pd_split_results.csv
```

## 核心策略说明

### PrefixAwareRouter

`PrefixAwareRouter` 会估算请求需要的 prefill block 数。如果目标 worker 已缓存相同 prefix，则只把 suffix token 视作未缓存 prefill；否则按完整 prompt 计算。最终 score 由未缓存 block 数和 worker 当前 active block 负载共同决定：

```text
score = uncached_prefill_blocks + load_weight * active_blocks
```

### RoundRobinRouter

按 worker 顺序轮转，作为最简单的 baseline。它仍会记录 prefix hit 和 estimated uncached block，便于和 prefix-aware 策略对比。

### LeastLoadedRouter

选择当前 `active_blocks` 最少的 worker，作为负载优先 baseline。

### PDSplitRouter

按 `long_prompt_threshold` 判断请求类型：

- `prompt_tokens >= threshold`：路由到 prefill worker。
- `prompt_tokens < threshold`：路由到 decode worker。

这个策略用于模拟将长 prompt prefill 和短请求 decode 分离的资源隔离效果，不包含跨 worker KV cache 传输。

## 注意事项

- 当前 worker cache 状态是近似状态，由脚本在路由后更新。
- 在线实验依赖 vLLM 的 `/v1/completions` 接口。
- `scripts/launch/` 中的虚拟环境路径和 GPU 编号是示例配置，需要按本机环境调整。
- 结果 CSV 目录会自动创建。
