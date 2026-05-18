import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "mini_platform").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.worker import WorkerState
from mini_platform.router import (
    PrefixAwareRouter,
    RoundRobinRouter,
    decision_to_row,
)
from workloads.prefix_routing import build_online_requests


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

WORKER_URLS = {
    "worker_0": "http://localhost:8000/v1/completions",
    "worker_1": "http://localhost:8001/v1/completions",
}

def build_workers():
    return [
        WorkerState(worker_id="worker_0"),
        WorkerState(worker_id="worker_1"),
    ]

def send_completion(worker_id, prompt, max_tokens=4):####
    url = WORKER_URLS[worker_id]

    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    start_time = time.time()
    response = requests.post(url, json=payload, timeout=120)#
    end_time = time.time()

    latency = end_time - start_time

    if response.status_code != 200:
        return {
            "status_code": response.status_code,
            "latency": latency,
            "output": response.text,
            "output_tokens": 0,
        }
    
    data = response.json()
    text = data["choices"][0]["text"]

    usage = data.get("usage", {})
    output_tokens = usage.get("completion_tokens", 0)

    return {
        "status_code": response.status_code,
        "latency": latency,
        "output": text.strip(),
        "output_tokens": output_tokens,
    }
    

def update_worker_state(worker, request, row):
    # Update platform-side worker state after routing.
    # This is our router's approximation of worker cache state.
    worker.add_cached_prefix(request.prefix_id)

    uncached_blocks = row.get("uncached_prefill_blocks", 0)
    if isinstance(uncached_blocks, int):
        worker.add_blocks(uncached_blocks)


def build_completed_row(row, result):
    row.update(
        {
            "status_code": result["status_code"],
            "latency": result["latency"],
            "output_tokens": result["output_tokens"],
            "output": result["output"],
        }
    )
    return row


def print_request_result(request, row, result):
    print(
        f"req={request.request_id:02d} "
        f"prefix={request.prefix_id[:8]} "
        f"worker={row['selected_worker']:<8} "
        f"hit={str(row.get('prefix_hit')):<5} "
        f"latency={result['latency']:.4f}s "
        f"status={result['status_code']} "
        f"output={result['output']!r}"
    )


def run_policy(policy, requests_list, backend_config, concurrency=1):
    workers = build_workers()

    if policy == "round_robin":
        router = RoundRobinRouter(workers)
    elif policy == "prefix_aware":
        router = PrefixAwareRouter(workers, load_weight=0.01)
    else:
        raise ValueError(f"Unknown policy: {policy}")

    rows = []
    pending = []

    print("=" * 80)
    print(
        f"Policy: {policy}, backend_config: {backend_config}, "
        f"concurrency: {concurrency}"
    )
    print("=" * 80)

    if concurrency == 1:
        for request in requests_list:
            worker, decision = router.route(request)

            result = send_completion(##
                worker_id=worker.worker_id,
                prompt=request.prompt_text,
                max_tokens=request.output_tokens,
            )

            row = decision_to_row(decision)
            row["backend_config"] = backend_config
            build_completed_row(row, result)
            rows.append(row)

            update_worker_state(worker, request, row)
            print_request_result(request, row, result)

        return rows

    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        for request in requests_list:
            worker, decision = router.route(request)

            row = decision_to_row(decision)
            row["backend_config"] = backend_config
            rows.append(row)

            update_worker_state(worker, request, row)

            future = executor.submit(
                send_completion,
                worker_id=worker.worker_id,
                prompt=request.prompt_text,
                max_tokens=request.output_tokens,
            )
            pending.append((request, row, future))

        for request, row, future in pending:
            result = future.result()
            build_completed_row(row, result)
            print_request_result(request, row, result)

    return rows


def save_rows(rows, output_path):
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "backend_config",
        "policy",
        "request_id",
        "selected_worker",
        "prompt_tokens",
        "score",
        "prefix_id",
        "prefix_hit",
        "prefix_tokens",
        "suffix_tokens",
        "total_prefill_blocks",
        "uncached_prefill_blocks",
        "active_blocks",
        "load_cost",
        "status_code",
        "latency",
        "output_tokens",
        "output",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    print("\n" + "-" * 80)
    print("Online Prefix Routing Summary")
    print("-" * 80)

    by_policy = {}

    for row in rows:
        by_policy.setdefault(row["policy"], []).append(row)

    for policy, policy_rows in by_policy.items():
        total = len(policy_rows)
        hits = sum(1 for row in policy_rows if row.get("prefix_hit") is True)
        avg_latency = sum(row["latency"] for row in policy_rows) / total
        total_uncached_blocks = sum(
            row.get("uncached_prefill_blocks", 0) for row in policy_rows
        )

        print(f"\nPolicy: {policy}")
        print(f"  Requests: {total}")
        print(f"  Prefix hit rate: {hits / total * 100:.2f}%")
        print(f"  Avg latency: {avg_latency:.4f} s")
        print(f"  Total estimated uncached prefill blocks: {total_uncached_blocks}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        type=str,
        choices=["round_robin", "prefix_aware", "both"],
        default="both",
        help="Routing policy to run.",
    )
    parser.add_argument(
        "--backend-config",
        type=str,
        default="apc_only",
        help="Backend config label, e.g. apc_only or apc_chunked_1024.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/online/online_prefix_routing_results.csv",
        help="Path to save online routing results.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="Number of concurrent HTTP requests to send.",
    )
    args = parser.parse_args()

    if args.concurrency < 1:
        parser.error("--concurrency must be >= 1")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    requests_list = build_online_requests(tokenizer)

    all_rows = []

    policies = (
        ["round_robin", "prefix_aware"]
        if args.policy == "both"
        else [args.policy]
    )

    for policy in policies:
        all_rows.extend(
            run_policy(
                policy=policy,
                requests_list=requests_list,
                backend_config=args.backend_config,
                concurrency=args.concurrency,
            )
        )
        print()

    save_rows(all_rows, args.output)
    summarize(all_rows)

    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
