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
                    "policy": row["policy"],
                    "request_id": int(row["request_id"]),
                    "prompt_tokens": int(row["prompt_tokens"]),
                    "score": float(row["score"]),
                    "prefix_tokens": int(row["prefix_tokens"]),
                    "suffix_tokens": int(row["suffix_tokens"]),
                    "selected_worker": row["selected_worker"],
                    "stage_type": row["stage_type"],
                    "long_prompt_threshold": int(row["long_prompt_threshold"]),
                }
            )

    return rows


def summarize(rows):
    by_worker = defaultdict(list)
    by_stage = defaultdict(list)
    threshold_mismatches = []

    for row in rows:
        by_worker[row["selected_worker"]].append(row)
        by_stage[row["stage_type"]].append(row)

        is_long = row["prompt_tokens"] >= row["long_prompt_threshold"]
        expected_stage = "prefill_heavy" if is_long else "decode_sensitive"

        if row["stage_type"] != expected_stage:
            threshold_mismatches.append(row)

    return {
        "total_requests": len(rows),
        "total_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "total_prefix_tokens": sum(row["prefix_tokens"] for row in rows),
        "total_suffix_tokens": sum(row["suffix_tokens"] for row in rows),
        "by_worker": summarize_groups(by_worker),
        "by_stage": summarize_groups(by_stage),
        "threshold_mismatches": threshold_mismatches,
    }


def summarize_groups(groups):
    summary = {}

    for name, group_rows in groups.items():
        prompt_tokens = [row["prompt_tokens"] for row in group_rows]
        prefix_tokens = [row["prefix_tokens"] for row in group_rows]
        suffix_tokens = [row["suffix_tokens"] for row in group_rows]

        summary[name] = {
            "count": len(group_rows),
            "total_prompt_tokens": sum(prompt_tokens),
            "avg_prompt_tokens": mean(prompt_tokens),
            "avg_prefix_tokens": mean(prefix_tokens),
            "avg_suffix_tokens": mean(suffix_tokens),
        }

    return summary


def print_group_summary(title, summary, total_prompt_tokens):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)

    for name in sorted(summary.keys()):
        item = summary[name]
        share = (
            item["total_prompt_tokens"] / total_prompt_tokens * 100
            if total_prompt_tokens
            else 0.0
        )

        print(f"\n{name}")
        print(f"  Requests: {item['count']}")
        print(f"  Total prompt tokens: {item['total_prompt_tokens']}")
        print(f"  Prompt token share: {share:.2f}%")
        print(f"  Avg prompt tokens/request: {item['avg_prompt_tokens']:.2f}")
        print(f"  Avg prefix tokens/request: {item['avg_prefix_tokens']:.2f}")
        print(f"  Avg suffix tokens/request: {item['avg_suffix_tokens']:.2f}")


def print_summary(summary):
    print("=" * 70)
    print("PD Split Routing Summary")
    print("=" * 70)
    print(f"Total requests: {summary['total_requests']}")
    print(f"Total prompt tokens: {summary['total_prompt_tokens']}")
    print(f"Total prefix tokens: {summary['total_prefix_tokens']}")
    print(f"Total suffix tokens: {summary['total_suffix_tokens']}")

    print_group_summary(
        "By Worker",
        summary["by_worker"],
        summary["total_prompt_tokens"],
    )
    print_group_summary(
        "By Stage",
        summary["by_stage"],
        summary["total_prompt_tokens"],
    )

    mismatches = summary["threshold_mismatches"]
    print("\n" + "-" * 70)
    print("Threshold Check")
    print("-" * 70)

    if not mismatches:
        print("All requests match the configured threshold routing rule.")
        return

    print(f"Mismatches: {len(mismatches)}")
    for row in mismatches:
        print(
            f"  request={row['request_id']} "
            f"prompt_tokens={row['prompt_tokens']} "
            f"threshold={row['long_prompt_threshold']} "
            f"stage={row['stage_type']}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="results/simulate/pd_split_results.csv",
        help="Path to PD split simulation CSV.",
    )
    args = parser.parse_args()

    csv_path = Path(args.input)

    if not csv_path.is_absolute():
        csv_path = PROJECT_ROOT / csv_path

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    rows = load_results(csv_path)
    summary = summarize(rows)
    print_summary(summary)


if __name__ == "__main__":
    main()
