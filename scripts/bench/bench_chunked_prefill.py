import argparse
import csv
import time
from pathlib import Path

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


PROJECT_ROOT = next(
    parent for parent in Path(__file__).resolve().parents
    if (parent / "mini_platform").is_dir()
)


BASE_CONTEXT = """
You are a helpful assistant. Read the following synthetic document carefully.

This document describes a mini inference platform for large language model serving.
It includes prefix caching, prefix-aware routing, paged KV cache management,
chunked prefill scheduling, and future PD-inspired resource isolation.

The platform receives multiple requests with different prompt lengths.
Some requests contain very long contexts, while others are short interactive queries.
The scheduler should avoid letting long prefill requests block decode-heavy requests.
"""

def make_prompt_with_target_tokens(tokenizer, target_tokens: int, question: str) -> str:
    text = BASE_CONTEXT

    while len(tokenizer.encode(text + question)) < target_tokens:
        text += BASE_CONTEXT#

    return text + "\n" + question


def build_prompts(tokenizer):
    workloads = [
        ("long", 3072, "Question: summarize the document in one sentence."),
        ("long", 3072, "Question: what scheduling mechanisms are mentioned?"),
        ("medium", 1536, "Question: what is prefix-aware routing?"),
        ("medium", 1536, "Question: what is chunked prefill?"),
        ("short", 256, "Question: answer briefly: what is KV cache?"),
        ("short", 256, "Question: answer briefly: what is TTFT?"),
        ("short", 256, "Question: answer briefly: what is TPOT?"),
        ("short", 256, "Question: answer briefly: what is batching?"),
    ]

    prompts = []
    metadata = []

    for request_id, (prompt_type, target_tokens, question) in enumerate(workloads):
        prompt = make_prompt_with_target_tokens(
            tokenizer=tokenizer,
            target_tokens=target_tokens,
            question=question,
        )
        prompt_tokens = len(tokenizer.encode(prompt))

        prompts.append(prompt)
        metadata.append(
            {
                "request_id": request_id,
                "prompt_type": prompt_type,
                "target_tokens": target_tokens,
                "prompt_tokens": prompt_tokens,
                "question": question,
            }
        )

    return prompts, metadata


def save_results(rows, output_path):
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "case_name",
        "enable_chunked_prefill",
        "max_num_batched_tokens",
        "num_requests",
        "total_prompt_tokens",
        "total_output_tokens",
        "elapsed_time",
        "prompt_tokens_per_sec",
        "output_tokens_per_sec",
        "total_tokens_per_sec",
    ]

    file_exists = output_path.exists()

    with open(output_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)#

        if not file_exists:
            writer.writeheader()

        writer.writerows(rows)

    
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--enable-chunked-prefill",
        action="store_true",
        help="Enable vLLM chunked prefill.",
    )
    parser.add_argument(
        "--enable-prefix-caching",
        action="store_true",
        help="Enable prefix caching during chunked prefill benchmark.",
    )
    parser.add_argument(
        "--max-num-batched-tokens",
        type=int,
        default=None,
        help="Token budget per scheduling iteration.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/bench/chunked_prefill_results.csv",
        help="Path to save benchmark results.",
    )
    args = parser.parse_args()

    apc_tag = "apc_on" if args.enable_prefix_caching else "apc_off"

    case_name = (
        f"chunked_{args.max_num_batched_tokens}_{apc_tag}"
        if args.enable_chunked_prefill
        else f"chunked_off_{apc_tag}"
    )

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    prompts, metadata = build_prompts(tokenizer)

    llm_kwargs = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "max_model_len": 4096,
        "gpu_memory_utilization": 0.6,
        "enforce_eager": True,
        "enable_prefix_caching": args.enable_prefix_caching,
        "enable_chunked_prefill": args.enable_chunked_prefill,
    }

    if args.max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    
    print("=" * 70)
    print(f"Case: {case_name}")
    print(f"enable_chunked_prefill: {args.enable_chunked_prefill}")
    print(f"max_num_batched_tokens: {args.max_num_batched_tokens}")
    print("=" * 70)

    for item in metadata:
        print(
            f"request={item['request_id']}"
            f"type={item['prompt_type']}"
            f"prompt_tokens={item['prompt_tokens']}"
        )

    llm = LLM(**llm_kwargs)#

    sampling_params = SamplingParams(
        temperature=0,
        max_tokens=16,
    )

    start_time = time.time()
    outputs = llm.generate(prompts, sampling_params=sampling_params)
    end_time = time.time()

    elapsed = end_time - start_time


    total_prompt_tokens = sum(item["prompt_tokens"] for item in metadata)
    total_output_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)

    prompt_tokens_per_sec = total_prompt_tokens / elapsed if elapsed > 0 else 0.0
    output_tokens_per_sec = total_output_tokens / elapsed if elapsed > 0 else 0.0
    total_tokens_per_sec = (
        (total_prompt_tokens + total_output_tokens) / elapsed if elapsed > 0 else 0.0
    )#


    print("\n" + "-" * 70)
    print("Chunked Prefill Benchmark Result")
    print("-" * 70)
    print(f"Elapsed time: {elapsed:.4f} s")
    print(f"Total prompt tokens: {total_prompt_tokens}")
    print(f"Total output tokens: {total_output_tokens}")
    print(f"Prompt tokens/s: {prompt_tokens_per_sec:.2f}")
    print(f"Output tokens/s: {output_tokens_per_sec:.2f}")
    print(f"Total tokens/s: {total_tokens_per_sec:.2f}")

    rows = [
        {
            "case_name": case_name,
            "enable_chunked_prefill": args.enable_chunked_prefill,
            "max_num_batched_tokens": args.max_num_batched_tokens,
            "num_requests": len(prompts),
            "total_prompt_tokens": total_prompt_tokens,
            "total_output_tokens": total_output_tokens,
            "elapsed_time": elapsed,
            "prompt_tokens_per_sec": prompt_tokens_per_sec,
            "output_tokens_per_sec": output_tokens_per_sec,
            "total_tokens_per_sec": total_tokens_per_sec,
        }
    ]

    save_results(rows, args.output)
    print(f"\nSaved results to {args.output}")


if __name__ == "__main__":
    main()
