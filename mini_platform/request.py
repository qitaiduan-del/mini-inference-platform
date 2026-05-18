import hashlib
from dataclasses import dataclass

@dataclass
class InferenceRequest:
    request_id: int
    prefix_id: str  #request belong to shared prefix table_A/doc_B/systerm_prompt_c
    prefix_text: str
    suffix_text: str
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int = 4
    adapter_id: str | None = None
    
    @property#
    def prompt_text(self) -> str:
        return self.prefix_text + self.suffix_text
    @property
    def prompt_tokens(self) -> int:
        return self.prefix_tokens + self.suffix_tokens
    
  

def compute_prefix_id(prefix_text: str) -> str:#
    return hashlib.sha256(prefix_text.encode("utf-8")).hexdigest()[:16]

def count_tokens(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text))


def make_request(
    request_id: int,
    tokenizer,
    prefix_text: str,
    suffix_text: str,
    output_tokens: int = 4,
    adapter_id: str | None = None,
) -> InferenceRequest:
    return InferenceRequest(
        request_id=request_id,
        prefix_id=compute_prefix_id(prefix_text),
        prefix_text=prefix_text,
        suffix_text=suffix_text,
        prefix_tokens=count_tokens(tokenizer,prefix_text),
        suffix_tokens=count_tokens(tokenizer,suffix_text),
        output_tokens=output_tokens,
        adapter_id=adapter_id,
    )

    