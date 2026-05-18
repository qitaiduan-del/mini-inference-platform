from mini_platform.request import make_request


ONLINE_LONG_PREFIX = (
    "You are a helpful assistant. Read the following long technical document "
    "carefully before answering. The document discusses LLM serving systems, "
    "prefill, decode, KV cache residency, batching, TTFT, TPOT, goodput, "
    "prefix caching, chunked prefill, scheduling interference, and "
    "PD-inspired resource isolation.\n"
    "In prefill-heavy workloads, long prompts consume substantial compute "
    "before the first generated token. In decode-sensitive workloads, users "
    "care about stable per-token latency and avoiding interference from large "
    "prefill jobs. A practical serving platform can reserve one worker for "
    "long prompts and another worker for short prompts without transferring "
    "KV cache between workers.\n"
) * 24

ONLINE_SHORT_PREFIX = "You are a helpful assistant.\n"

SIM_LONG_PREFIX = """
You are a helpful assistant. Read the following long document carefully.
This document discusses LLM serving, prefill, decode, KV cache, batching,
TTFT, TPOT, Goodput, prefix caching, chunked prefill, and PD separation.
""" * 40

SIM_SHORT_PREFIX = """
You are a helpful assistant.
"""


def build_online_requests(tokenizer):
    specs = [
        ("long", ONLINE_LONG_PREFIX, "Question: summarize the serving strategy in one sentence."),
        ("short", ONLINE_SHORT_PREFIX, "Question: what is TTFT?"),
        ("short", ONLINE_SHORT_PREFIX, "Question: what is KV cache?"),
        ("long", ONLINE_LONG_PREFIX, "Question: explain prefill and decode briefly."),
        ("short", ONLINE_SHORT_PREFIX, "Question: what is TPOT?"),
        ("long", ONLINE_LONG_PREFIX, "Question: what problem does resource isolation reduce?"),
        ("short", ONLINE_SHORT_PREFIX, "Question: define goodput in a few words."),
        ("long", ONLINE_LONG_PREFIX, "Question: why can long prompts affect short requests?"),
        ("short", ONLINE_SHORT_PREFIX, "Question: what is prefix caching?"),
        ("long", ONLINE_LONG_PREFIX, "Question: describe PD-inspired split without KV transfer."),
        ("short", ONLINE_SHORT_PREFIX, "Question: what is batching?"),
        ("short", ONLINE_SHORT_PREFIX, "Question: answer with the word ready."),
    ]

    return [
        {
            "request": make_request(
                request_id,
                tokenizer,
                prefix,
                suffix,
                output_tokens=8,
            ),
            "request_type": request_type,
        }
        for request_id, (request_type, prefix, suffix) in enumerate(specs)
    ]


def build_simulation_requests(tokenizer):
    return [
        make_request(
            0,
            tokenizer,
            SIM_LONG_PREFIX,
            "Question: summarize the document in one sentence.",
        ),
        make_request(
            1,
            tokenizer,
            SIM_SHORT_PREFIX,
            "Question: what is TTFT?",
        ),
        make_request(
            2,
            tokenizer,
            SIM_LONG_PREFIX,
            "Question: explain prefill and decode.",
        ),
        make_request(
            3,
            tokenizer,
            SIM_SHORT_PREFIX,
            "Question: what is KV cache?",
        ),
        make_request(
            4,
            tokenizer,
            SIM_LONG_PREFIX,
            "Question: what is PD separation?",
        ),
        make_request(
            5,
            tokenizer,
            SIM_SHORT_PREFIX,
            "Question: what is TPOT?",
        ),
    ]
