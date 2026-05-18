import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.request import make_request
from mini_platform.worker import WorkerState
from mini_platform.router import PDSplitRouter, decision_to_row


LONG_PREFIX = """
You are a helpful assistant. Read the following long document carefully.
This document discusses LLM serving, prefill, decode, KV cache, batching,
TTFT, TPOT, Goodput, prefix caching, chunked prefill, and PD separation.
""" * 40

SHORT_PREFIX = """
You are a helpful assistant.
"""


def build_requests(tokenizer):
    return [
        make_request(
            0,
            tokenizer,
            LONG_PREFIX,
            "Question: summarize the document in one sentence.",
        ),
        make_request(
            1,
            tokenizer,
            SHORT_PREFIX,
            "Question: what is TTFT?",
        ),
        make_request(
            2,
            tokenizer,
            LONG_PREFIX,
            "Question: explain prefill and decode.",
        ),
        make_request(
            3,
            tokenizer,
            SHORT_PREFIX,
            "Question: what is KV cache?",
        ),
        make_request(
            4,
            tokenizer,
            LONG_PREFIX,
            "Question: what is PD separation?",
        ),
        make_request(
            5,
            tokenizer,
            SHORT_PREFIX,
            "Question: what is TPOT?",
        ),
    ]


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
        default="results/pd_split_results.csv",
        help="Path to save PD split simulation results.",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    requests = build_requests(tokenizer)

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
