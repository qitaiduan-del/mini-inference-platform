from dataclasses import dataclass, field

@dataclass
class WorkerState:
    worker_id: str
    cached_prefixes: set[str] = field(default_factory=set)
    active_blocks: int = 0
    num_running_requests: int = 0

    def add_cached_prefix(self, prefix_id: str) -> None:
        self.cached_prefixes.add(prefix_id)

    def add_blocks(self, num_blocks: int) -> None:
        self.active_blocks += num_blocks