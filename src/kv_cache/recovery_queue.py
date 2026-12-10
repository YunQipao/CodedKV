"""Monotonic same-version recovery membership until a single admission freeze."""
from dataclasses import dataclass, field


@dataclass
class Recovery:
    identity: object
    positions: tuple[int, ...]
    deadline_ns: int
    remaining: set[int] = field(init=False, repr=False)
    frozen: bool = field(default=False, init=False)

    def __post_init__(self):
        if not self.positions or self.positions[0] < 0 or tuple(sorted(set(self.positions))) != self.positions:
            raise ValueError("invalid initial recovery set")
        self.remaining = set(self.positions)

    def receive(self, identity, positions, arrived_ns):
        """Consume an already validated original receipt for this request."""
        if identity != self.identity:
            raise ValueError("receipt identity mismatch")
        if self.frozen or arrived_ns > self.deadline_ns:
            return 0
        if not set(positions).issubset(self.positions):
            raise ValueError("receipt lies outside this recovery plan")
        before = len(self.remaining)
        self.remaining.difference_update(positions)
        return before-len(self.remaining)

    def freeze(self):
        if self.frozen:
            raise RuntimeError("recovery already submitted")
        self.frozen = True
        return sorted(self.remaining)
