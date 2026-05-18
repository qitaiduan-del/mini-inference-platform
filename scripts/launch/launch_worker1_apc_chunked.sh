#!/usr/bin/env bash
set -e

source ~/projects/vllm-demo/bin/activate
unset LD_LIBRARY_PATH

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen2.5-0.5B-Instruct \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.45 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-num-batched-tokens 1024