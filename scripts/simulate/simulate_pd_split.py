import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "mini_platform").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.worker import WorkerState
from mini_platform.router import PDSplitRouter, decision_to_row
from workloads.pd_split import build_simulation_requests


def save_rows(rows, output_path):
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "policy",
        "request_id",
        "prompt_tokens",
        "score",
        "prefix_tokens",
        "suffix_tokens",
        "selected_worker",
        "stage_type",
        "long_prompt_threshold",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    grouped = defaultdict(list)

    for row in rows:
        grouped[row["selected_worker"]].append(row)

    print("\n" + "-" * 70)
    print("PD-inspired Split Summary")
    print("-" * 70)

    for worker_id, worker_rows in grouped.items():
        total_prompt_tokens = sum(row["prompt_tokens"] for row in worker_rows)
        print(f"\nWorker: {worker_id}")
        print(f"  Requests: {len(worker_rows)}")
        print(f"  Total prompt tokens: {total_prompt_tokens}")
        print(
            "  Stage types: "
            + ", ".join(sorted(set(row["stage_type"] for row in worker_rows)))
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--threshold",
        type=int,
        default=1024,
        help="Prompt token threshold for routing long prompts to prefill worker.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/simulate/pd_split_results.csv",
        help="Path to save PD split simulation results.",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    requests = build_simulation_requests(tokenizer)

    prefill_worker = WorkerState(worker_id="prefill_worker")
    decode_worker = WorkerState(worker_id="decode_worker")

    router = PDSplitRouter(
        prefill_worker=prefill_worker,
        decode_worker=decode_worker,
        long_prompt_threshold=args.threshold,
    )

    rows = []

    print("=" * 70)
    print("Policy: pd_split")
    print("=" * 70)

    for request in requests:
        worker, decision = router.route(request)

        print(
            f"req={request.request_id:02d} "
            f"prompt_tokens={request.prompt_tokens:<5} "
            f"worker={worker.worker_id:<15} "
            f"stage={decision.details['stage_type']}"
        )

        rows.append(decision_to_row(decision))

    save_rows(rows, args.output)
    summarize(rows)

    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
