from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mini_platform.request import InferenceRequest
from mini_platform.worker import WorkerState


def estimate_blocks(num_tokens: int, block_size: int = 16) -> int:
    return (num_tokens + block_size - 1) // block_size


@dataclass
class RoutingDecision:
    request_id: int
    policy: str
    selected_worker: str
    prompt_tokens: int
    score: float
    details: dict[str, Any] = field(default_factory=dict)


def decision_to_row(decision: RoutingDecision) -> dict[str, Any]:
    return {
        "request_id": decision.request_id,
        "policy": decision.policy,
        "selected_worker": decision.selected_worker,
        "prompt_tokens": decision.prompt_tokens,
        "score": decision.score,
        **decision.details,
    }


class PrefixAwareRouter:
    def __init__(
        self,
        workers: list[WorkerState],
        block_size: int = 16,
        load_weight: float = 0.01,
    ) -> None:
        if not workers:
            raise ValueError("workers must not be empty")

        self.workers = workers
        self.block_size = block_size
        self.load_weight = load_weight

    def route(self, request: InferenceRequest) -> tuple[WorkerState, RoutingDecision]:
        best_worker: WorkerState | None = None
        best_decision: RoutingDecision | None = None
        best_score = float("inf")

        total_prefill_blocks = estimate_blocks(
            request.prompt_tokens,
            block_size=self.block_size,
        )

        suffix_blocks = estimate_blocks(
            request.suffix_tokens,
            block_size=self.block_size,
        )

        for worker in self.workers:
            prefix_hit = request.prefix_id in worker.cached_prefixes

            if prefix_hit:
                uncached_prefill_blocks = suffix_blocks
            else:
                uncached_prefill_blocks = total_prefill_blocks

            load_cost = self.load_weight * worker.active_blocks
            score = uncached_prefill_blocks + load_cost

            decision = RoutingDecision(
                request_id=request.request_id,
                policy="prefix_aware",
                selected_worker=worker.worker_id,
                prompt_tokens=request.prompt_tokens,
                score=score,
                details={
                    "prefix_id": request.prefix_id,
                    "prefix_hit": prefix_hit,
                    "prefix_tokens": request.prefix_tokens,
                    "suffix_tokens": request.suffix_tokens,
                    "total_prefill_blocks": total_prefill_blocks,
                    "uncached_prefill_blocks": uncached_prefill_blocks,
                    "active_blocks": worker.active_blocks,
                    "load_cost": load_cost,
                },
            )

            if score < best_score:
                best_score = score
                best_worker = worker
                best_decision = decision

        assert best_worker is not None
        assert best_decision is not None
        return best_worker, best_decision


class RoundRobinRouter:
    def __init__(
        self,
        workers: list[WorkerState],
        block_size: int = 16,
    ) -> None:
        if not workers:
            raise ValueError("workers must not be empty")

        self.workers = workers
        self.block_size = block_size
        self.next_idx = 0

    def route(self, request: InferenceRequest) -> tuple[WorkerState, RoutingDecision]:
        worker = self.workers[self.next_idx]
        self.next_idx = (self.next_idx + 1) % len(self.workers)

        prefix_hit = request.prefix_id in worker.cached_prefixes
        total_prefill_blocks = estimate_blocks(
            request.prompt_tokens,
            block_size=self.block_size,
        )
        suffix_blocks = estimate_blocks(
            request.suffix_tokens,
            block_size=self.block_size,
        )

        if prefix_hit:
            uncached_prefill_blocks = suffix_blocks
        else:
            uncached_prefill_blocks = total_prefill_blocks

        decision = RoutingDecision(
            request_id=request.request_id,
            policy="round_robin",
            selected_worker=worker.worker_id,
            prompt_tokens=request.prompt_tokens,
            score=float(uncached_prefill_blocks),
            details={
                "prefix_id": request.prefix_id,
                "prefix_hit": prefix_hit,
                "prefix_tokens": request.prefix_tokens,
                "suffix_tokens": request.suffix_tokens,
                "total_prefill_blocks": total_prefill_blocks,
                "uncached_prefill_blocks": uncached_prefill_blocks,
                "active_blocks": worker.active_blocks,
                "load_cost": 0.0,
            },
        )

        return worker, decision
    

class LeastLoadedRouter:
    def __init__(self, workers: list[WorkerState], block_size: int = 16) -> None:
        if not workers:
            raise ValueError("workers must not be empty")
        self.workers = workers
        self.block_size = block_size

    def route(self, request: InferenceRequest) -> tuple[WorkerState, RoutingDecision]:
        worker = min(self.workers, key=lambda w: w.active_blocks)

        prefix_hit = request.prefix_id in worker.cached_prefixes
        total_prefill_blocks = estimate_blocks(
            request.prompt_tokens,
            block_size=self.block_size,
        )
        suffix_blocks = estimate_blocks(
            request.suffix_tokens,
            block_size=self.block_size,
        )

        uncached_prefill_blocks = suffix_blocks if prefix_hit else total_prefill_blocks

        decision = RoutingDecision(
            request_id=request.request_id,
            policy="least_loaded",
            selected_worker=worker.worker_id,
            prompt_tokens=request.prompt_tokens,
            score=float(worker.active_blocks),
            details={
                "prefix_id": request.prefix_id,
                "prefix_hit": prefix_hit,
                "prefix_tokens": request.prefix_tokens,
                "suffix_tokens": request.suffix_tokens,
                "total_prefill_blocks": total_prefill_blocks,
                "uncached_prefill_blocks": uncached_prefill_blocks,
                "active_blocks": worker.active_blocks,
                "load_cost": float(worker.active_blocks),
            },
        )

        return worker, decision
    

    #disaggregate PD
class PDSplitRouter:
    def __init__(
            self,
            prefill_worker: WorkerState,
            decode_worker: WorkerState,
            long_prompt_threshold: int = 1024,
    ) -> None:
        self.prefill_worker = prefill_worker
        self.decode_worker = decode_worker
        self.long_prompt_threshold = long_prompt_threshold

    def route(self, request: InferenceRequest) -> tuple[WorkerState, RoutingDecision]:
         is_long_prompt = request.prompt_tokens >= self.long_prompt_threshold

         if is_long_prompt:
             selected_worker = self.prefill_worker
             stage_type = "prefill_heavy"
         else:
             selected_worker = self.decode_worker
             stage_type = "decode_sensitive"

         decision = RoutingDecision(
            request_id=request.request_id,
            policy="pd_split",
            selected_worker=selected_worker.worker_id,
            prompt_tokens=request.prompt_tokens,
            score=float(request.prompt_tokens),
            details={
                "prefix_tokens": request.prefix_tokens,
                "suffix_tokens": request.suffix_tokens,
                "stage_type": stage_type,
                "long_prompt_threshold": self.long_prompt_threshold,
            },
         )
         
         return selected_worker, decision
    
        
