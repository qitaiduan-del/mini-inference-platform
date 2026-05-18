import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "mini_platform").is_dir()
)
sys.path.insert(0, str(PROJECT_ROOT))

from mini_platform.stats import mean


def load_results(csv_path):
    rows = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(
                {
                    "case_name": row["case_name"],
                    "request_id": int(row["request_id"]),
                    "question": row["question"],
                    "prompt_tokens": int(row["prompt_tokens"]),
                    "output_tokens": int(row["output_tokens"]),
                    "generation_time": float(row["generation_time"]),
                    "output": row["output"],
                }
            )

    return rows


def summarize(rows, skip_first=True):
    grouped = defaultdict(list)

    for row in rows:
        if skip_first and row["request_id"] == 0:
            continue

        grouped[row["case_name"]].append(row)

    summary = {}

    for case_name,case_rows in grouped.items():
        times = [row["generation_time"] for row in case_rows]
        prompt_tokens = [row["prompt_tokens"] for row in case_rows]
        output_tokens = [row["output_tokens"] for row in case_rows]

        summary[case_name] = {
            "count": len(times),
            "avg_generation_time": mean(times),
            "min_generation_time": min(times) if times else 0.0,
            "max_generation_time": max(times) if times else 0.0,
            "avg_prompt_tokens": mean(prompt_tokens),
            "avg_output_tokens": mean(output_tokens),
        }

    return summary


def print_summary(summary):
    print("=" * 60)
    print("Prefix Caching Benchmark Summary")
    print("=" * 60)

    for case_name in sorted(summary.keys()):
        item = summary[case_name]
        print(f"\nCase: {case_name}")
        print(f"  Count: {item['count']}")
        print(f"  Avg generation time: {item['avg_generation_time']:.6f} s")
        print(f"  Min generation time: {item['min_generation_time']:.6f} s")
        print(f"  Max generation time: {item['max_generation_time']:.6f} s")
        print(f"  Avg prompt tokens: {item['avg_prompt_tokens']:.2f}")
        print(f"  Avg output tokens: {item['avg_output_tokens']:.2f}")
    if "apc_off" in summary and "apc_on" in summary:
        off_time = summary["apc_off"]["avg_generation_time"]
        on_time = summary["apc_on"]["avg_generation_time"]

        if off_time > 0:
            speedup = (off_time - on_time) / off_time * 100
            ratio = off_time / on_time if on_time > 0 else float("inf")

            print("\n" + "-" * 60)
            print("APC Effect")
            print("-" * 60)
            print(f"APC off avg: {off_time:.6f} s")
            print(f"APC on  avg: {on_time:.6f} s")
            print(f"Latency reduction: {speedup:.2f}%")
            print(f"Speedup ratio: {ratio:.2f}x")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="results/bench/prefix_cache_results.csv",
        help="Path to prefix cache benchmark CSV.",
    )
    parser.add_argument(
        "--include-first",
        action="store_true",
        help="Include request_id=0 when computing averages.",
    )
    args = parser.parse_args()

    csv_path = Path(args.input)

    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows = load_results(csv_path)
    summary = summarize(rows, skip_first=not args.include_first)
    print_summary(summary)


if __name__ == "__main__":
    main()
