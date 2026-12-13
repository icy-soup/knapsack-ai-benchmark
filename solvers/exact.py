from __future__ import annotations

import time
from typing import Any, List
import numpy as np

from core.base import BaseSolver, SolveResult


class GreedySolver(BaseSolver):
    """Value-density greedy baseline O(n log n)."""

    name = "Greedy"

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        n = len(weights)
        order = sorted(range(n), key=lambda i: values[i] / max(weights[i], 1e-9), reverse=True)
        selected: List[int] = []
        total_w = 0
        total_v = 0
        for i in order:
            if total_w + weights[i] <= capacity:
                selected.append(i)
                total_w += weights[i]
                total_v += values[i]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected.sort()
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=float(total_v),
            total_weight=float(total_w),
            feasible=(total_w <= capacity),
            elapsed_ms=elapsed_ms,
        )


class DPSolver(BaseSolver):
    """Exact 0-1 knapsack DP (vectorized 1D + traceback when feasible).

    Demonstrates pseudo-polynomial O(n*C) behavior. Includes a memory/timeout
    guard so huge capacity C doesn't crash the process.
    """

    name = "DP"

    def __init__(self, max_capacity: int = 2_000_000, timeout_sec: float = 8.0):
        self.max_capacity = max_capacity
        self.timeout_sec = timeout_sec

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        n = len(weights)
        cap = int(capacity)

        if cap > self.max_capacity:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SolveResult(
                algorithm=self.name,
                selected=[],
                total_value=float("nan"),
                total_weight=0.0,
                feasible=False,
                elapsed_ms=elapsed_ms,
                meta={"status": "skipped_capacity_too_large", "capacity": cap},
            )

        # Use uint8 choice table for traceback if n * (cap + 1) <= 30_000_000 bytes (~30MB)
        keep_trace = (n * (cap + 1) <= 30_000_000)
        dp = np.zeros(cap + 1, dtype=np.int64)
        choice = np.zeros((n, cap + 1), dtype=np.uint8) if keep_trace else None

        timed_out = False
        for i in range(n):
            if (time.perf_counter() - t0) > self.timeout_sec:
                timed_out = True
                break
            w = int(weights[i])
            v = int(values[i])
            if w > cap:
                continue
            cand = dp[:-w] + v
            prev = dp[w:]
            take = cand > prev
            if keep_trace:
                choice[i, w:] = take.astype(np.uint8)
            dp[w:] = np.where(take, cand, prev)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if timed_out:
            return SolveResult(
                algorithm=self.name,
                selected=[],
                total_value=float("nan"),
                total_weight=0.0,
                feasible=False,
                elapsed_ms=elapsed_ms,
                meta={"status": "timeout"},
            )

        best_val = int(dp[cap])
        selected: List[int] = []
        total_w = 0
        if keep_trace:
            c = cap
            for i in range(n - 1, -1, -1):
                if choice[i, c] == 1:
                    selected.append(i)
                    c -= int(weights[i])
                    total_w += int(weights[i])
            selected.sort()
        else:
            # Value-only mode for large C (still exact optimum)
            total_w = int(np.argmax(dp == best_val))

        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=float(best_val),
            total_weight=float(total_w),
            feasible=True,
            elapsed_ms=elapsed_ms,
            meta={"status": "optimal", "traced": keep_trace},
        )


class BranchAndBoundSolver(BaseSolver):
    """Exact Depth-First Branch and Bound with fractional LP upper bound."""

    name = "BranchAndBound"

    def __init__(self, timeout_sec: float = 5.0):
        self.timeout_sec = timeout_sec

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        n = len(weights)
        order = sorted(range(n), key=lambda i: values[i] / max(weights[i], 1e-9), reverse=True)
        w_s = [int(weights[i]) for i in order]
        v_s = [int(values[i]) for i in order]

        # Initialize incumbent with greedy solution
        best_val = 0
        best_mask = [0] * n
        cur_w = 0
        for idx in range(n):
            if cur_w + w_s[idx] <= capacity:
                cur_w += w_s[idx]
                best_val += v_s[idx]
                best_mask[idx] = 1

        def upper_bound(idx: int, curr_w: int, curr_v: int) -> float:
            rem = capacity - curr_w
            bound = float(curr_v)
            k = idx
            while k < n and w_s[k] <= rem:
                rem -= w_s[k]
                bound += v_s[k]
                k += 1
            if k < n and rem > 0:
                bound += v_s[k] * (rem / w_s[k])
            return bound

        nodes_visited = 0
        timed_out = False
        # Iterative DFS stack: (idx, curr_w, curr_v, taken_list)
        stack: List[tuple[int, int, int, List[int]]] = [(0, 0, 0, [])]

        while stack:
            nodes_visited += 1
            if (nodes_visited & 4095) == 0 and (time.perf_counter() - t0) > self.timeout_sec:
                timed_out = True
                break

            idx, cw, cv, taken = stack.pop()
            if idx == n:
                if cv > best_val:
                    best_val = cv
                    best_mask = [0] * n
                    for t_idx in taken:
                        best_mask[t_idx] = 1
                continue

            if upper_bound(idx, cw, cv) <= best_val + 1e-9:
                continue

            # Push exclude branch first, then include branch (so include is explored first)
            stack.append((idx + 1, cw, cv, taken))
            if cw + w_s[idx] <= capacity:
                new_v = cv + v_s[idx]
                new_taken = taken + [idx]
                if new_v > best_val:
                    best_val = new_v
                    best_mask = [0] * n
                    for t_idx in new_taken:
                        best_mask[t_idx] = 1
                stack.append((idx + 1, cw + w_s[idx], new_v, new_taken))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected = sorted(order[i] for i in range(n) if best_mask[i] == 1)
        total_w = sum(weights[i] for i in selected)
        total_v = sum(values[i] for i in selected)
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=float(total_v),
            total_weight=float(total_w),
            feasible=(total_w <= capacity),
            elapsed_ms=elapsed_ms,
            meta={"nodes_visited": nodes_visited, "optimal": not timed_out},
        )


class HillClimbingSolver(BaseSolver):
    """Random-restart steepest-ascent Hill Climbing (Lecture 3.3)."""

    name = "HillClimbing"

    def __init__(self, restarts: int = 10, max_iters: int = 200, seed: int = 42):
        self.restarts = restarts
        self.max_iters = max_iters
        self.seed = seed

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        seed = int(kwargs.get("seed", self.seed))
        restarts = int(kwargs.get("restarts", self.restarts))
        max_iters = int(kwargs.get("max_iters", self.max_iters))
        rng = np.random.default_rng(seed)

        n = len(weights)
        w = np.asarray(weights, dtype=np.int64)
        v = np.asarray(values, dtype=np.int64)

        best_global_val = -1
        best_global_x = np.zeros(n, dtype=np.int8)
        history: List[float] = []

        for _ in range(restarts):
            # Random feasible initialization
            perm = rng.permutation(n)
            x = np.zeros(n, dtype=np.int8)
            cw = 0
            for i in perm:
                if rng.random() < 0.5 and cw + w[i] <= capacity:
                    x[i] = 1
                    cw += int(w[i])
            cv = int(np.dot(x, v))

            for _ in range(max_iters):
                improved = False
                best_nb_val = cv
                best_nb_idx = -1
                for i in range(n):
                    if x[i] == 0:
                        if cw + w[i] <= capacity and cv + v[i] > best_nb_val:
                            best_nb_val = cv + int(v[i])
                            best_nb_idx = i
                if best_nb_idx != -1:
                    x[best_nb_idx] = 1
                    cw += int(w[best_nb_idx])
                    cv = best_nb_val
                    improved = True
                else:
                    # Try 1-out-1-in swap to escape simple plateaus
                    ones = np.flatnonzero(x == 1)
                    zeros = np.flatnonzero(x == 0)
                    if len(ones) > 0 and len(zeros) > 0:
                        rng.shuffle(ones)
                        rng.shuffle(zeros)
                        for i_out in ones[: min(len(ones), 20)]:
                            for j_in in zeros[: min(len(zeros), 20)]:
                                nw = cw - int(w[i_out]) + int(w[j_in])
                                nv = cv - int(v[i_out]) + int(v[j_in])
                                if nw <= capacity and nv > cv:
                                    x[i_out] = 0
                                    x[j_in] = 1
                                    cw, cv = nw, nv
                                    improved = True
                                    break
                            if improved:
                                break

                if cv > best_global_val:
                    best_global_val = cv
                    best_global_x = x.copy()
                history.append(float(best_global_val))
                if not improved:
                    break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected = [int(i) for i in np.flatnonzero(best_global_x == 1)]
        total_w = float(np.dot(best_global_x, w))
        total_v = float(np.dot(best_global_x, v))
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=total_v,
            total_weight=total_w,
            feasible=(total_w <= capacity),
            elapsed_ms=elapsed_ms,
            history=history,
        )
