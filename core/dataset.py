from __future__ import annotations

from typing import List
import numpy as np

from .base import KnapsackInstance


def generate_instance(
    n: int,
    dist_type: str = "uncorrelated",
    capacity_ratio: float = 0.5,
    weight_scale: int = 100,
    seed: int = 42,
    name: str | None = None,
) -> KnapsackInstance:
    """Generate a standard 0-1 knapsack instance following Pisinger's taxonomy.

    dist_type:
      - 'uncorrelated': w_i, v_i ~ U[1, R]
      - 'weakly_correlated': w_i ~ U[1, R], v_i ~ U[max(1, w_i - R/10), w_i + R/10]
      - 'strongly_correlated': w_i ~ U[1, R], v_i = w_i + R/10
    """
    rng = np.random.default_rng(seed)
    R = max(10, int(weight_scale))
    weights = rng.integers(1, R + 1, size=n).astype(int)

    if dist_type == "uncorrelated":
        values = rng.integers(1, R + 1, size=n).astype(int)
    elif dist_type == "weakly_correlated":
        delta = max(1, R // 10)
        low = np.maximum(1, weights - delta)
        high = weights + delta + 1
        values = np.array([int(rng.integers(lo, hi)) for lo, hi in zip(low, high)], dtype=int)
    elif dist_type == "strongly_correlated":
        delta = max(1, R // 10)
        values = (weights + delta).astype(int)
    else:
        raise ValueError(f"Unknown dist_type: {dist_type}")

    capacity = max(1, int(round(float(np.sum(weights)) * capacity_ratio)))
    inst_name = name or f"{dist_type}_n{n}_r{capacity_ratio:.2f}_s{seed}"
    return KnapsackInstance(
        name=inst_name,
        weights=weights.tolist(),
        values=values.tolist(),
        capacity=capacity,
        dist_type=dist_type,
    )


def get_delta_force_intro_instance() -> KnapsackInstance:
    """Classic 5-item Delta Force intro instance (capacity=20 slots, optimal=358)."""
    return KnapsackInstance(
        name="delta_force_intro_5",
        item_names=["动力电池组", "云存储阵列", "摄影机", "珠宝头冠", "显卡"],
        weights=[12, 6, 4, 3, 2],
        values=[180, 145, 65, 30, 33],
        capacity=20,
        dist_type="delta_intro",
    )


def get_greedy_counterexample() -> KnapsackInstance:
    """Adversarial instance where value-density greedy fails badly (ratio -> 0.5 or worse)."""
    return KnapsackInstance(
        name="greedy_counterexample",
        item_names=["高密度小件A", "大件B", "大件C"],
        weights=[1, 50, 50],
        values=[2, 99, 99],
        capacity=100,
        dist_type="counterexample",
    )
