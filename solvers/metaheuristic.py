from __future__ import annotations

import math
import time
from typing import Any, List
import numpy as np

from core.base import BaseSolver, SolveResult


def _greedy_repair(
    x: np.ndarray,
    w: np.ndarray,
    v: np.ndarray,
    capacity: int,
    density_asc: np.ndarray,
    density_desc: np.ndarray,
) -> np.ndarray:
    """Repair an infeasible solution by dropping lowest-density items, then greedily refilling."""
    cw = int(np.dot(x, w))
    if cw > capacity:
        for i in density_asc:
            if x[i] == 1:
                x[i] = 0
                cw -= int(w[i])
                if cw <= capacity:
                    break
    for i in density_desc:
        if x[i] == 0 and cw + int(w[i]) <= capacity:
            x[i] = 1
            cw += int(w[i])
    return x


class SimulatedAnnealingSolver(BaseSolver):
    """Simulated Annealing for 0-1 Knapsack (Lecture 3.4)."""

    name = "SA"

    def __init__(
        self,
        t_init: float = 500.0,
        t_min: float = 0.5,
        cooling_rate: float = 0.985,
        iters_per_temp: int = 20,
        seed: int = 42,
    ):
        self.t_init = t_init
        self.t_min = t_min
        self.cooling_rate = cooling_rate
        self.iters_per_temp = iters_per_temp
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
        t_init = float(kwargs.get("t_init", self.t_init))
        t_min = float(kwargs.get("t_min", self.t_min))
        cooling_rate = float(kwargs.get("cooling_rate", self.cooling_rate))
        iters_per_temp = int(kwargs.get("iters_per_temp", self.iters_per_temp))

        rng = np.random.default_rng(seed)
        n = len(weights)
        w = np.asarray(weights, dtype=np.int64)
        v = np.asarray(values, dtype=np.int64)
        density = v / np.maximum(w, 1e-9)
        density_asc = np.argsort(density)
        density_desc = density_asc[::-1]

        # Scale initial temperature relative to average item value
        scale_t = max(t_init, float(np.mean(v)) * 2.0)

        # Random feasible start
        x = np.zeros(n, dtype=np.int8)
        cw = 0
        for i in rng.permutation(n):
            if rng.random() < 0.5 and cw + int(w[i]) <= capacity:
                x[i] = 1
                cw += int(w[i])
        cv = int(np.dot(x, v))

        best_x = x.copy()
        best_v = cv
        history: List[float] = [float(best_v)]

        temp = scale_t
        while temp > t_min:
            for _ in range(iters_per_temp):
                cand = x.copy()
                # Flip 1 bit or swap 2 bits
                if rng.random() < 0.7 or n < 2:
                    idx = int(rng.integers(0, n))
                    cand[idx] ^= 1
                else:
                    i, j = rng.choice(n, size=2, replace=False)
                    cand[i] ^= 1
                    cand[j] ^= 1

                # Repair if overweight
                if int(np.dot(cand, w)) > capacity:
                    cand = _greedy_repair(cand, w, v, capacity, density_asc, density_desc)

                cand_v = int(np.dot(cand, v))
                delta = cand_v - cv
                if delta >= 0 or rng.random() < math.exp(delta / max(temp, 1e-9)):
                    x = cand
                    cv = cand_v
                    if cv > best_v:
                        best_v = cv
                        best_x = x.copy()

            history.append(float(best_v))
            temp *= cooling_rate

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected = [int(i) for i in np.flatnonzero(best_x == 1)]
        total_w = float(np.dot(best_x, w))
        total_v = float(np.dot(best_x, v))
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=total_v,
            total_weight=total_w,
            feasible=(total_w <= capacity),
            elapsed_ms=elapsed_ms,
            history=history,
        )


class GeneticAlgorithmSolver(BaseSolver):
    """Genetic Algorithm for 0-1 Knapsack (Lecture 3.4).

    Supports two constraint-handling modes for ablation:
      - mode='repair': greedy repair + refill (high feasibility & accuracy)
      - mode='penalty': linear penalty for overweight individuals
    """

    def __init__(
        self,
        pop_size: int = 60,
        generations: int = 120,
        crossover_rate: float = 0.85,
        mutation_rate: float | None = None,
        mode: str = "repair",
        seed: int = 42,
    ):
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.mode = mode
        self.seed = seed
        self.name = "GA_Repair" if mode == "repair" else "GA_Penalty"

    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        seed = int(kwargs.get("seed", self.seed))
        pop_size = int(kwargs.get("pop_size", self.pop_size))
        generations = int(kwargs.get("generations", self.generations))
        crossover_rate = float(kwargs.get("crossover_rate", self.crossover_rate))
        mode = str(kwargs.get("mode", self.mode))

        rng = np.random.default_rng(seed)
        n = len(weights)
        w = np.asarray(weights, dtype=np.int64)
        v = np.asarray(values, dtype=np.int64)
        mut_rate = float(kwargs.get("mutation_rate", self.mutation_rate or max(1.0 / max(n, 1), 0.015)))

        density = v / np.maximum(w, 1e-9)
        density_asc = np.argsort(density)
        density_desc = density_asc[::-1]
        max_density = float(np.max(density)) if n > 0 else 1.0
        penalty_coeff = max_density * 2.0

        # Initialize population
        pop = (rng.random((pop_size, n)) < 0.35).astype(np.int8)
        if mode == "repair":
            for k in range(pop_size):
                pop[k] = _greedy_repair(pop[k], w, v, capacity, density_asc, density_desc)

        def eval_pop(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            tw = P @ w
            tv = P @ v
            if mode == "penalty":
                over = np.maximum(0, tw - capacity)
                fit = tv.astype(np.float64) - penalty_coeff * over.astype(np.float64)
            else:
                fit = np.where(tw <= capacity, tv.astype(np.float64), -1e9)
            return fit, tv, tw

        fit, tv, tw = eval_pop(pop)
        best_feasible_v = -1.0
        best_feasible_x = np.zeros(n, dtype=np.int8)
        feasible_mask = tw <= capacity
        if np.any(feasible_mask):
            idx_b = int(np.argmax(np.where(feasible_mask, tv, -1)))
            best_feasible_v = float(tv[idx_b])
            best_feasible_x = pop[idx_b].copy()

        history: List[float] = [max(0.0, best_feasible_v)]
        feasible_counts: List[float] = [float(np.mean(feasible_mask))]

        for _ in range(generations):
            # Elitism: preserve top 2
            elite_idx = np.argsort(fit)[-2:]
            new_pop = [pop[elite_idx[0]].copy(), pop[elite_idx[1]].copy()]

            while len(new_pop) < pop_size:
                # Tournament selection (size 3)
                t1 = rng.integers(0, pop_size, size=3)
                p1 = pop[t1[int(np.argmax(fit[t1]))]]
                t2 = rng.integers(0, pop_size, size=3)
                p2 = pop[t2[int(np.argmax(fit[t2]))]]

                if rng.random() < crossover_rate and n > 1:
                    mask = rng.random(n) < 0.5
                    c1 = np.where(mask, p1, p2).astype(np.int8)
                    c2 = np.where(mask, p2, p1).astype(np.int8)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                # Bit-flip mutation
                m1 = rng.random(n) < mut_rate
                m2 = rng.random(n) < mut_rate
                c1[m1] ^= 1
                c2[m2] ^= 1

                if mode == "repair":
                    c1 = _greedy_repair(c1, w, v, capacity, density_asc, density_desc)
                    c2 = _greedy_repair(c2, w, v, capacity, density_asc, density_desc)

                new_pop.append(c1)
                if len(new_pop) < pop_size:
                    new_pop.append(c2)

            pop = np.asarray(new_pop, dtype=np.int8)
            fit, tv, tw = eval_pop(pop)
            feasible_mask = tw <= capacity
            feasible_counts.append(float(np.mean(feasible_mask)))

            if np.any(feasible_mask):
                idx_b = int(np.argmax(np.where(feasible_mask, tv, -1)))
                if float(tv[idx_b]) > best_feasible_v:
                    best_feasible_v = float(tv[idx_b])
                    best_feasible_x = pop[idx_b].copy()
            history.append(max(0.0, best_feasible_v))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected = [int(i) for i in np.flatnonzero(best_feasible_x == 1)]
        total_w = float(np.dot(best_feasible_x, w))
        total_v = float(np.dot(best_feasible_x, v))
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=total_v,
            total_weight=total_w,
            feasible=(total_w <= capacity and best_feasible_v >= 0),
            elapsed_ms=elapsed_ms,
            history=history,
            meta={"avg_pop_feasible_rate": float(np.mean(feasible_counts))},
        )


class BPSOSolver(BaseSolver):
    """Binary Particle Swarm Optimization (Lecture 3.5 Swarm Intelligence)."""

    name = "BPSO"

    def __init__(
        self,
        n_particles: int = 45,
        iterations: int = 120,
        w_inertia: float = 0.72,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max: float = 4.0,
        seed: int = 42,
    ):
        self.n_particles = n_particles
        self.iterations = iterations
        self.w_inertia = w_inertia
        self.c1 = c1
        self.c2 = c2
        self.v_max = v_max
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
        n_particles = int(kwargs.get("n_particles", self.n_particles))
        iterations = int(kwargs.get("iterations", self.iterations))

        rng = np.random.default_rng(seed)
        n = len(weights)
        w = np.asarray(weights, dtype=np.int64)
        v = np.asarray(values, dtype=np.int64)
        density = v / np.maximum(w, 1e-9)
        density_asc = np.argsort(density)
        density_desc = density_asc[::-1]

        pos = (rng.random((n_particles, n)) < 0.4).astype(np.int8)
        for k in range(n_particles):
            pos[k] = _greedy_repair(pos[k], w, v, capacity, density_asc, density_desc)
        vel = rng.uniform(-1.0, 1.0, size=(n_particles, n))

        pbest_pos = pos.copy()
        pbest_val = (pos @ v).astype(np.float64)
        g_idx = int(np.argmax(pbest_val))
        gbest_pos = pbest_pos[g_idx].copy()
        gbest_val = float(pbest_val[g_idx])
        history: List[float] = [gbest_val]

        for _ in range(iterations):
            r1 = rng.random((n_particles, n))
            r2 = rng.random((n_particles, n))
            vel = (
                self.w_inertia * vel
                + self.c1 * r1 * (pbest_pos - pos)
                + self.c2 * r2 * (gbest_pos - pos)
            )
            vel = np.clip(vel, -self.v_max, self.v_max)
            prob = 1.0 / (1.0 + np.exp(-vel))
            pos = (rng.random((n_particles, n)) < prob).astype(np.int8)

            for k in range(n_particles):
                if int(np.dot(pos[k], w)) > capacity:
                    pos[k] = _greedy_repair(pos[k], w, v, capacity, density_asc, density_desc)
                val_k = float(np.dot(pos[k], v))
                if val_k > pbest_val[k]:
                    pbest_val[k] = val_k
                    pbest_pos[k] = pos[k].copy()
                    if val_k > gbest_val:
                        gbest_val = val_k
                        gbest_pos = pos[k].copy()

            history.append(gbest_val)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        selected = [int(i) for i in np.flatnonzero(gbest_pos == 1)]
        total_w = float(np.dot(gbest_pos, w))
        total_v = float(np.dot(gbest_pos, v))
        return SolveResult(
            algorithm=self.name,
            selected=selected,
            total_value=total_v,
            total_weight=total_w,
            feasible=(total_w <= capacity),
            elapsed_ms=elapsed_ms,
            history=history,
        )
