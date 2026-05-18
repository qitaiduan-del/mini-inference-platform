import argparse
import csv
import sys#
from pathlib import Path
from collections import defaultdict
from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.request import InferenceRequest, make_request
from mini_platform.worker import WorkerState
from mini_platform.router import (
    LeastLoadedRouter,
    PrefixAwareRouter,
    RoundRobinRouter,
    decision_to_row,
)


def build_requests(tokenizer):
    table_a = "You are a helpful assistant.\n# Table A\nJohn Doe is 29.\nJane Smith is 34.\n"
    table_b = "You are a helpful assistant.\n# Table B\nAlice Johnson is 27.\nBob Brown is 45.\n"
    table_c = "You are a helpful assistant.\n# Table C\nCarol White is 31.\nDave Green is 28.\n"
    return [
        make_request(0, tokenizer, table_a, "Question: what is the age of John Doe? Answer only the age: "),
        make_request(1, tokenizer, table_a, "Question: what is the age of Jane Smith? Answer only the age: "),
        make_request(2, tokenizer, table_b, "Question: what is the age of Alice Johnson? Answer only the age: "),
        make_request(3, tokenizer, table_a, "Question: what is the age of John Doe? Answer only the age: "),
        make_request(4, tokenizer, table_c, "Question: what is the age of Carol White? Answer only the age: "),
        make_request(5, tokenizer, table_b, "Question: what is the age of Bob Brown? Answer only the age: "),
        make_request(6, tokenizer, table_a, "Question: what is the age of Jane Smith? Answer only the age: "),
        make_request(7, tokenizer, table_c, "Question: what is the age of Dave Green? Answer only the age: "),
        make_request(8, tokenizer, table_b, "Question: what is the age of Alice Johnson? Answer only the age: "),
        make_request(9, tokenizer, table_a, "Question: what is the age of John Doe? Answer only the age: "),
    ]

def build_workers() -> list[WorkerState]:
    return [
        WorkerState(worker_id="worker_0", cached_prefixes=set(), active_blocks=0),
        WorkerState(worker_id="worker_1", cached_prefixes=set(), active_blocks=0),
    ]

def save_rows(rows: list[dict], output_path: str) -> None:
    output_path = Path(output_path)
    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "request_id",
        "prefix_id",
        "selected_worker",
        "prefix_hit",
        "prompt_tokens",
        "prefix_tokens",
        "suffix_tokens",
        "total_prefill_blocks",
        "uncached_prefill_blocks",
        "active_blocks",
        "load_cost",
        "score",
        "policy",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

def run_policy(policy: str, requests: list[InferenceRequest]) -> list[dict]:
    workers = build_workers()

    if policy == "round_robin":
        router = RoundRobinRouter(workers)
    elif policy == "prefix_aware":
        router = PrefixAwareRouter(workers, load_weight=0.01)
    elif policy == "least_loaded":
        router = LeastLoadedRouter(workers)
    else:
        raise ValueError(f"Unknown policy: {policy}")

    rows = []

    print("=" * 70)
    print(f"Policy: {policy}")
    print("=" * 70)

    for request in requests:
        worker, decision = router.route(request)

        print(
            f"req={request.request_id:02d} "
            f"prefix={request.prefix_id:<8} "
            f"worker={worker.worker_id:<8} "
            f"hit={str(decision.details['prefix_hit']):<5} "
            f"uncached_blocks={decision.details['uncached_prefill_blocks']:<4} "
            f"score={decision.score:.2f}"
        )

        worker.add_cached_prefix(request.prefix_id)
        worker.add_blocks(decision.details["uncached_prefill_blocks"])

        rows.append(decision_to_row(decision))

    return rows


def summarize(rows: list[dict]) -> None:
    print("\n" + "-" * 70)
    print("Summary")
    print("-" * 70)

    by_policy = defaultdict(list)
    for row in rows:
        by_policy[row["policy"]].append(row)

    for policy, policy_rows in by_policy.items():
        total = len(policy_rows)
        hits = sum(1 for row in policy_rows if row["prefix_hit"])
        total_uncached_blocks = sum(row["uncached_prefill_blocks"] for row in policy_rows)
        avg_uncached_blocks = total_uncached_blocks / total if total else 0.0

        print(f"\nPolicy: {policy}")
        print(f"  Requests: {total}")
        print(f"  Prefix hit rate: {hits / total * 100:.2f}%")
        print(f"  Total uncached prefill blocks: {total_uncached_blocks}")
        print(f"  Avg uncached prefill blocks/request: {avg_uncached_blocks:.2f}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=str,
        default="results/prefix_router_results.csv",
        help="Path to save routing simulation results.",
    )
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    requests = build_requests(tokenizer)

    all_rows = []
    for policy in ["round_robin", "least_loaded", "prefix_aware"]:
        policy_rows = run_policy(policy, requests)
        all_rows.extend(policy_rows)
        print()
    
    save_rows(all_rows, args.output)
    summarize(all_rows)

    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
