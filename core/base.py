from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class KnapsackInstance:
    name: str
    weights: List[int]
    values: List[int]
    capacity: int
    dist_type: str = "uncorrelated"
    item_names: List[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.weights)


@dataclass
class SolveResult:
    algorithm: str
    selected: List[int]
    total_value: float
    total_weight: float
    feasible: bool
    elapsed_ms: float
    history: List[float] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)


class BaseSolver:
    name: str = "BaseSolver"

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        raise NotImplementedError

    def solve_instance(self, inst: KnapsackInstance, **kwargs: Any) -> SolveResult:
        return self.solve(inst.weights, inst.values, inst.capacity, **kwargs)
