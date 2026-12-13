from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.base import BaseSolver
from core.dataset import (
    generate_instance,
    get_delta_force_intro_instance,
    get_greedy_counterexample,
)
from scenario.real_world import compare_1d_vs_2d_delta_force
from solvers.exact import BranchAndBoundSolver, DPSolver, GreedySolver, HillClimbingSolver
from solvers.metaheuristic import BPSOSolver, GeneticAlgorithmSolver, SimulatedAnnealingSolver
from solvers.neural import NeuralKnapsackSolver


RESULTS_DIR = ROOT / "results"


def _gap_pct(val: float, opt: float) -> float:
    if np.isnan(val) or np.isnan(opt) or opt <= 0:
        return float("nan")
    return max(0.0, (opt - val) / opt * 100.0)


def get_standard_solvers(neural_solver: NeuralKnapsackSolver) -> List[BaseSolver]:
    return [
        GreedySolver(),
        DPSolver(max_capacity=2_000_000, timeout_sec=6.0),
        BranchAndBoundSolver(timeout_sec=1.5),
        HillClimbingSolver(restarts=8, max_iters=150, seed=42),
        SimulatedAnnealingSolver(t_init=400.0, t_min=0.5, cooling_rate=0.98, iters_per_temp=15, seed=42),
        GeneticAlgorithmSolver(pop_size=50, generations=100, mode="repair", seed=42),
        BPSOSolver(n_particles=40, iterations=100, seed=42),
        neural_solver,
    ]


def run_exp1_scale_n(solvers: List[BaseSolver], n_list=(20, 50, 100, 200, 500), reps: int = 5) -> pd.DataFrame:
    rows = []
    dp_ref = DPSolver()
    for n in n_list:
        for r in range(reps):
            inst = generate_instance(n=n, dist_type="uncorrelated", capacity_ratio=0.5, weight_scale=100, seed=100 + r)
            opt_val = dp_ref.solve_instance(inst).total_value
            for solver in solvers:
                res = solver.solve_instance(inst, seed=42 + r)
                rows.append(
                    {
                        "n": n,
                        "rep": r,
                        "capacity": inst.capacity,
                        "algorithm": solver.name,
                        "total_value": res.total_value,
                        "opt_value": opt_val,
                        "gap_pct": _gap_pct(res.total_value, opt_val),
                        "elapsed_ms": res.elapsed_ms,
                        "feasible": res.feasible,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp1_scale_n.csv", index=False, encoding="utf-8-sig")
    return df


def run_exp2_capacity(solvers: List[BaseSolver]) -> tuple[pd.DataFrame, pd.DataFrame]:
    # 2a: Capacity numeric scale (fixed n=100, weight_scale multiplied)
    rows_scale = []
    scale_configs = [10, 100, 1000, 10000]  # C roughly 250, 2500, 25000, 250000
    for w_scale in scale_configs:
        for r in range(3):
            inst = generate_instance(n=100, dist_type="uncorrelated", capacity_ratio=0.5, weight_scale=w_scale, seed=200 + r)
            # Get exact reference via B&B (fast for uncorrelated even when C is huge)
            bnb_ref = BranchAndBoundSolver(timeout_sec=2.0).solve_instance(inst)
            opt_val = bnb_ref.total_value
            for solver in solvers:
                res = solver.solve_instance(inst, seed=42 + r)
                rows_scale.append(
                    {
                        "weight_scale": w_scale,
                        "capacity": inst.capacity,
                        "rep": r,
                        "algorithm": solver.name,
                        "total_value": res.total_value,
                        "opt_value": opt_val,
                        "gap_pct": _gap_pct(res.total_value, opt_val),
                        "elapsed_ms": res.elapsed_ms,
                        "feasible": res.feasible,
                    }
                )
    df_scale = pd.DataFrame(rows_scale)
    df_scale.to_csv(RESULTS_DIR / "exp2a_capacity_scale.csv", index=False, encoding="utf-8-sig")

    # 2b: Capacity tightness ratio (0.1 to 0.9)
    rows_ratio = []
    dp_ref = DPSolver()
    for ratio in [0.1, 0.3, 0.5, 0.7, 0.9]:
        for r in range(5):
            inst = generate_instance(n=100, dist_type="uncorrelated", capacity_ratio=ratio, weight_scale=100, seed=300 + r)
            opt_val = dp_ref.solve_instance(inst).total_value
            for solver in solvers:
                res = solver.solve_instance(inst, seed=42 + r)
                rows_ratio.append(
                    {
                        "capacity_ratio": ratio,
                        "capacity": inst.capacity,
                        "rep": r,
                        "algorithm": solver.name,
                        "total_value": res.total_value,
                        "opt_value": opt_val,
                        "gap_pct": _gap_pct(res.total_value, opt_val),
                        "elapsed_ms": res.elapsed_ms,
                        "feasible": res.feasible,
                    }
                )
    df_ratio = pd.DataFrame(rows_ratio)
    df_ratio.to_csv(RESULTS_DIR / "exp2b_capacity_ratio.csv", index=False, encoding="utf-8-sig")
    return df_scale, df_ratio


def run_exp3_distributions(solvers: List[BaseSolver], reps: int = 5) -> pd.DataFrame:
    rows = []
    dp_ref = DPSolver()
    for dist in ["uncorrelated", "weakly_correlated", "strongly_correlated"]:
        for r in range(reps):
            inst = generate_instance(n=100, dist_type=dist, capacity_ratio=0.5, weight_scale=100, seed=400 + r)
            opt_val = dp_ref.solve_instance(inst).total_value
            for solver in solvers:
                res = solver.solve_instance(inst, seed=42 + r)
                rows.append(
                    {
                        "dist_type": dist,
                        "rep": r,
                        "algorithm": solver.name,
                        "total_value": res.total_value,
                        "opt_value": opt_val,
                        "gap_pct": _gap_pct(res.total_value, opt_val),
                        "elapsed_ms": res.elapsed_ms,
                        "feasible": res.feasible,
                    }
                )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "exp3_distributions.csv", index=False, encoding="utf-8-sig")
    return df


def run_exp4_mechanism_and_neural(neural_solver: NeuralKnapsackSolver) -> None:
    dp_ref = DPSolver()

    # 4a: Convergence curves on n=100 uncorrelated
    inst_conv = generate_instance(n=100, dist_type="uncorrelated", capacity_ratio=0.5, weight_scale=100, seed=500)
    opt_conv = dp_ref.solve_instance(inst_conv).total_value
    iter_solvers = [
        HillClimbingSolver(restarts=10, max_iters=120, seed=42),
        SimulatedAnnealingSolver(t_init=400.0, t_min=0.5, cooling_rate=0.97, iters_per_temp=15, seed=42),
        GeneticAlgorithmSolver(pop_size=50, generations=120, mode="repair", seed=42),
        GeneticAlgorithmSolver(pop_size=50, generations=120, mode="penalty", seed=42),
        BPSOSolver(n_particles=40, iterations=120, seed=42),
    ]
    conv_rows = []
    for s in iter_solvers:
        res = s.solve_instance(inst_conv, seed=42)
        for step, val in enumerate(res.history):
            conv_rows.append(
                {
                    "algorithm": s.name,
                    "step": step,
                    "best_value": val,
                    "opt_value": opt_conv,
                    "ratio_pct": (val / opt_conv) * 100.0,
                }
            )
    pd.DataFrame(conv_rows).to_csv(RESULTS_DIR / "exp4a_convergence.csv", index=False, encoding="utf-8-sig")

    # 4b: GA Repair vs Penalty ablation (n=100, 10 seeds)
    abl_rows = []
    for r in range(10):
        inst = generate_instance(n=100, dist_type="uncorrelated", capacity_ratio=0.5, weight_scale=100, seed=600 + r)
        opt_val = dp_ref.solve_instance(inst).total_value
        for mode in ["repair", "penalty"]:
            ga = GeneticAlgorithmSolver(pop_size=50, generations=100, mode=mode, seed=42 + r)
            res = ga.solve_instance(inst, seed=42 + r)
            abl_rows.append(
                {
                    "mode": mode,
                    "rep": r,
                    "total_value": res.total_value,
                    "opt_value": opt_val,
                    "gap_pct": _gap_pct(res.total_value, opt_val),
                    "elapsed_ms": res.elapsed_ms,
                    "avg_pop_feasible_rate": res.meta.get("avg_pop_feasible_rate", 1.0),
                }
            )
    pd.DataFrame(abl_rows).to_csv(RESULTS_DIR / "exp4b_ga_ablation.csv", index=False, encoding="utf-8-sig")

    # 4c: Neural generalization (in-dist n=50 uncorrelated vs larger n & strongly_correlated)
    gen_rows = []
    configs = [
        ("n=50 不相关 (训练同分布)", 50, "uncorrelated"),
        ("n=100 不相关 (2倍规模)", 100, "uncorrelated"),
        ("n=200 不相关 (4倍规模)", 200, "uncorrelated"),
        ("n=50 强相关 (跨分布)", 50, "strongly_correlated"),
        ("n=100 强相关 (跨规模+跨分布)", 100, "strongly_correlated"),
    ]
    greedy = GreedySolver()
    ga_rep = GeneticAlgorithmSolver(pop_size=50, generations=100, mode="repair", seed=42)
    for label, n, dist in configs:
        for r in range(10):
            inst = generate_instance(n=n, dist_type=dist, capacity_ratio=0.5, weight_scale=100, seed=700 + r)
            opt_val = dp_ref.solve_instance(inst).total_value
            for solver in [neural_solver, greedy, ga_rep]:
                res = solver.solve_instance(inst, seed=42 + r)
                gen_rows.append(
                    {
                        "setting": label,
                        "n": n,
                        "dist_type": dist,
                        "rep": r,
                        "algorithm": solver.name,
                        "gap_pct": _gap_pct(res.total_value, opt_val),
                        "elapsed_ms": res.elapsed_ms,
                    }
                )
    pd.DataFrame(gen_rows).to_csv(RESULTS_DIR / "exp4c_neural_generalization.csv", index=False, encoding="utf-8-sig")


def run_all_benchmarks() -> Dict[str, object]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    print("[1/6] Loading / training lightweight PyTorch NeuralKnapsackSolver...")
    neural_solver = NeuralKnapsackSolver(auto_train=True)
    solvers = get_standard_solvers(neural_solver)

    print("[2/6] Running Exp 1: item count n scaling...")
    df1 = run_exp1_scale_n(solvers)

    print("[3/6] Running Exp 2: capacity scale & tightness ratio...")
    df2a, df2b = run_exp2_capacity(solvers)

    print("[4/6] Running Exp 3: distribution difficulty...")
    df3 = run_exp3_distributions(solvers)

    print("[5/6] Running Exp 4: convergence, GA ablation & neural generalization...")
    run_exp4_mechanism_and_neural(neural_solver)

    print("[6/6] Running Delta Force intro & 2D real-world scenario + greedy counterexample...")
    intro = get_delta_force_intro_instance()
    intro_dp = DPSolver().solve_instance(intro)
    intro_greedy = GreedySolver().solve_instance(intro)
    ce = get_greedy_counterexample()
    ce_dp = DPSolver().solve_instance(ce)
    ce_greedy = GreedySolver().solve_instance(ce)
    delta_2d = compare_1d_vs_2d_delta_force(max_slots=35, max_weight_kg=30.0)

    summary = {
        "delta_intro_5": {
            "dp_value": intro_dp.total_value,
            "dp_selected": [intro.item_names[i] for i in intro_dp.selected],
            "greedy_value": intro_greedy.total_value,
            "greedy_selected": [intro.item_names[i] for i in intro_greedy.selected],
        },
        "greedy_counterexample": {
            "dp_value": ce_dp.total_value,
            "greedy_value": ce_greedy.total_value,
            "greedy_ratio": ce_greedy.total_value / ce_dp.total_value,
        },
        "delta_2d_comparison": delta_2d,
        "neural_train_losses": neural_solver.train_losses,
    }
    (RESULTS_DIR / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("All benchmarks completed and saved to:", RESULTS_DIR)
    return summary


if __name__ == "__main__":
    run_all_benchmarks()
