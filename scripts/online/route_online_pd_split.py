import argparse
import csv
import sys
import time
from collections import defaultdict
from pathlib import Path

import requests
from transformers import AutoTokenizer

PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "mini_platform").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.worker import WorkerState
from mini_platform.stats import mean, percentile
from workloads.pd_split import build_online_requests


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

WORKER_URLS = {
    "worker_0": "http://localhost:8000/v1/completions",
    "worker_1": "http://localhost:8001/v1/completions",
}

def build_workers():
    return {
        "worker_0": WorkerState(worker_id="worker_0"),
        "worker_1": WorkerState(worker_id="worker_1"),
    }


def send_completion(worker_id, prompt, max_tokens=8):
    url = WORKER_URLS[worker_id]
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "temperature": 0,
        "max_tokens": max_tokens,
    }

    start_time = time.time()

    try:
        response = requests.post(url, json=payload, timeout=120)
        latency = time.time() - start_time
    except requests.RequestException as exc:
        return {
            "status_code": 0,
            "latency": time.time() - start_time,
            "output_tokens": 0,
            "output": str(exc),
        }

    if response.status_code != 200:
        return {
            "status_code": response.status_code,
            "latency": latency,
            "output_tokens": 0,
            "output": response.text,
        }

    data = response.json()
    usage = data.get("usage", {})
    text = data["choices"][0]["text"]

    return {
        "status_code": response.status_code,
        "latency": latency,
        "output_tokens": usage.get("completion_tokens", 0),
        "output": text.strip(),
    }


def select_worker(policy, request, threshold):
    if policy == "single_worker":
        return "worker_0"

    if policy == "pd_split":
        if request.prompt_tokens >= threshold:
            return "worker_0"
        return "worker_1"

    raise ValueError(f"Unknown policy: {policy}")


def run_policy(policy, request_items, backend_config, threshold):
    workers = build_workers()
    rows = []

    print("=" * 80)
    print(
        f"Policy: {policy}, backend_config: {backend_config}, "
        f"threshold: {threshold}"
    )
    print("=" * 80)

    for item in request_items:
        request = item["request"]
        request_type = item["request_type"]
        worker_id = select_worker(policy, request, threshold)
        worker = workers[worker_id]

        result = send_completion(
            worker_id=worker.worker_id,
            prompt=request.prompt_text,
            max_tokens=request.output_tokens,
        )

        row = {
            "backend_config": backend_config,
            "policy": policy,
            "request_id": request.request_id,
            "request_type": request_type,
            "prompt_tokens": request.prompt_tokens,
            "selected_worker": worker.worker_id,
            "latency": result["latency"],
            "status_code": result["status_code"],
            "output_tokens": result["output_tokens"],
            "output": result["output"],
        }
        rows.append(row)

        print(
            f"req={request.request_id:02d} "
            f"type={request_type:<5} "
            f"prompt_tokens={request.prompt_tokens:<5} "
            f"worker={worker.worker_id:<8} "
            f"latency={result['latency']:.4f}s "
            f"status={result['status_code']} "
            f"output={result['output']!r}"
        )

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
        "request_type",
        "prompt_tokens",
        "selected_worker",
        "latency",
        "status_code",
        "output_tokens",
        "output",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    print("\n" + "-" * 80)
    print("Online PD-inspired Split Summary")
    print("-" * 80)

    by_policy = defaultdict(list)

    for row in rows:
        by_policy[row["policy"]].append(row)

    for policy, policy_rows in by_policy.items():
        long_latencies = [
            row["latency"] for row in policy_rows if row["request_type"] == "long"
        ]
        short_latencies = [
            row["latency"] for row in policy_rows if row["request_type"] == "short"
        ]
        all_latencies = [row["latency"] for row in policy_rows]

        print(f"\nPolicy: {policy}")
        print(f"  Requests: {len(policy_rows)}")
        print(f"  Avg latency: {mean(all_latencies):.4f} s")
        print(f"  Long request avg latency: {mean(long_latencies):.4f} s")
        print(f"  Short request avg latency: {mean(short_latencies):.4f} s")
        print(f"  Short request p95 latency: {percentile(short_latencies, 95):.4f} s")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--policy",
        type=str,
        choices=["single_worker", "pd_split", "both"],
        default="both",
        help="Routing policy to run.",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=1024,
        help="Prompt token threshold for routing long prompts to worker_0.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/online/online_pd_split_results.csv",
        help="Path to save online PD split results.",
    )
    parser.add_argument(
        "--backend-config",
        type=str,
        default="apc_only",
        help="Backend config label, e.g. apc_only or apc_chunked_1024.",
    )
    args = parser.parse_args()

    if args.threshold < 0:
        parser.error("--threshold must be >= 0")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    request_items = build_online_requests(tokenizer)

    policies = (
        ["single_worker", "pd_split"]
        if args.policy == "both"
        else [args.policy]
    )

    all_rows = []

    for policy in policies:
        all_rows.extend(
            run_policy(
                policy=policy,
                request_items=request_items,
                backend_config=args.backend_config,
                threshold=args.threshold,
            )
        )
        print()

    save_rows(all_rows, args.output)
    summarize(all_rows)

    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
