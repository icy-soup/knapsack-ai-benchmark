from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.dataset import (
    generate_instance,
    get_delta_force_intro_instance,
    get_greedy_counterexample,
)
from scenario.real_world import DELTA_ITEMS_30, compare_1d_vs_2d_delta_force
from solvers.exact import BranchAndBoundSolver, DPSolver, GreedySolver, HillClimbingSolver
from solvers.metaheuristic import BPSOSolver, GeneticAlgorithmSolver, SimulatedAnnealingSolver
from solvers.neural import NeuralKnapsackSolver

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

st.set_page_config(
    page_title="背包优化问题多算法实验台",
    page_icon="🎒",
    layout="wide",
)


@st.cache_resource
def load_neural_solver() -> NeuralKnapsackSolver:
    return NeuralKnapsackSolver(auto_train=True)


def build_solver_registry() -> dict:
    return {
        "Greedy": GreedySolver(),
        "DP": DPSolver(max_capacity=2_000_000, timeout_sec=5.0),
        "BranchAndBound": BranchAndBoundSolver(timeout_sec=2.0),
        "HillClimbing": HillClimbingSolver(restarts=8, max_iters=150, seed=42),
        "SA": SimulatedAnnealingSolver(t_init=400.0, t_min=0.5, cooling_rate=0.98, iters_per_temp=15, seed=42),
        "GA_Repair": GeneticAlgorithmSolver(pop_size=50, generations=100, mode="repair", seed=42),
        "GA_Penalty": GeneticAlgorithmSolver(pop_size=50, generations=100, mode="penalty", seed=42),
        "BPSO": BPSOSolver(n_particles=40, iterations=100, seed=42),
        "Neural_Attention": load_neural_solver(),
    }


st.title("🎒 背包优化问题多算法实验台")
st.caption("《人工智能基础》期末大作业（题目 34） | 覆盖精确算法、局部搜索、元启发式、群体智能与学习型 AI")

tab1, tab2, tab3 = st.tabs([
    "⚡ 单实例在线对比",
    "📊 四组基准实验总览",
    "🎮 《三角洲行动》二维实战",
])

# ==================== TAB 1: Single-Instance Arena ====================
with tab1:
    col_cfg, col_main = st.columns([1, 2.4])
    with col_cfg:
        st.subheader("算例配置")
        preset = st.selectbox(
            "选择算例类型",
            ["随机生成算例", "《三角洲行动》5件引入算例", "贪心失效反例"],
        )
        if preset == "随机生成算例":
            n_items = st.slider("物品数量 n", 10, 300, 60, step=10)
            dist_label = st.selectbox(
                "数据分布",
                ["uncorrelated", "weakly_correlated", "strongly_correlated"],
                format_func=lambda x: {
                    "uncorrelated": "随机不相关",
                    "weakly_correlated": "弱相关",
                    "strongly_correlated": "强相关难例 (v = w + R)",
                }[x],
            )
            cap_ratio = st.slider("背包容量占比 C / Σw", 0.1, 0.9, 0.5, step=0.05)
            w_scale = st.select_slider("重量数值量级 R", options=[20, 100, 500, 2000, 10000], value=100)
            seed = st.number_input("随机种子", min_value=0, max_value=9999, value=42)
            inst = generate_instance(
                n=n_items,
                dist_type=dist_label,
                capacity_ratio=cap_ratio,
                weight_scale=w_scale,
                seed=int(seed),
            )
        elif preset == "《三角洲行动》5件引入算例":
            inst = get_delta_force_intro_instance()
        else:
            inst = get_greedy_counterexample()

        st.info(f"当前算例：物品数 n = {inst.n}，背包容量 C = {inst.capacity}，总重量 = {sum(inst.weights)}")

        registry = build_solver_registry()
        chosen_algs = st.multiselect(
            "选择参与对比的算法",
            list(registry.keys()),
            default=["Greedy", "DP", "BranchAndBound", "HillClimbing", "SA", "GA_Repair", "BPSO", "Neural_Attention"],
        )
        run_btn = st.button("🚀 运行对比", type="primary", use_container_width=True)

    with col_main:
        if run_btn or "last_arena_results" not in st.session_state:
            results = []
            for name in chosen_algs:
                res = registry[name].solve_instance(inst)
                results.append(res)
            st.session_state["last_arena_results"] = (inst, results)

        cur_inst, results = st.session_state["last_arena_results"]
        # Reference optimum
        opt_candidates = [r.total_value for r in results if r.feasible and r.algorithm in ("DP", "BranchAndBound")]
        ref_opt = max(opt_candidates) if opt_candidates else max((r.total_value for r in results if r.feasible), default=1.0)

        rows = []
        for r in results:
            gap = max(0.0, (ref_opt - r.total_value) / ref_opt * 100.0) if (r.feasible and ref_opt > 0) else float("nan")
            rows.append(
                {
                    "算法": r.algorithm,
                    "总价值": round(r.total_value, 1) if pd.notna(r.total_value) else None,
                    "占用容量": round(r.total_weight, 1),
                    "可行": "✅" if r.feasible else "❌",
                    "相对最优 Gap (%)": round(gap, 3) if pd.notna(gap) else None,
                    "耗时 (ms)": round(r.elapsed_ms, 3),
                    "选中件数": len(r.selected),
                }
            )
        df_res = pd.DataFrame(rows)
        st.subheader("求解结果对比")
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            fig1, ax1 = plt.subplots(figsize=(5.5, 3.6))
            valid_df = df_res.dropna(subset=["总价值"])
            ax1.barh(valid_df["算法"], valid_df["总价值"], color="#2B6CB0")
            ax1.set_xlabel("总价值")
            ax1.set_title("各算法求解总价值")
            ax1.grid(True, axis="x", linestyle="--", alpha=0.3)
            st.pyplot(fig1)
            plt.close(fig1)
        with c2:
            fig2, ax2 = plt.subplots(figsize=(5.5, 3.6))
            ax2.barh(df_res["算法"], df_res["耗时 (ms)"], color="#DD6B20")
            ax2.set_xscale("log")
            ax2.set_xlabel("运行时间 (ms，对数轴)")
            ax2.set_title("各算法运行耗时")
            ax2.grid(True, axis="x", linestyle="--", alpha=0.3)
            st.pyplot(fig2)
            plt.close(fig2)

        iter_results = [r for r in results if len(r.history) > 1]
        if iter_results:
            st.subheader("迭代算法收敛曲线")
            fig3, ax3 = plt.subplots(figsize=(10, 3.5))
            for r in iter_results:
                ax3.plot(r.history, linewidth=2, label=r.algorithm)
            ax3.axhline(ref_opt, color="#111111", linestyle="--", linewidth=1, label=f"参考最优 ({ref_opt:.0f})")
            ax3.set_xlabel("迭代步数")
            ax3.set_ylabel("当前最优总价值")
            ax3.grid(True, linestyle="--", alpha=0.35)
            ax3.legend(ncol=3, fontsize=8.5)
            st.pyplot(fig3)
            plt.close(fig3)

# ==================== TAB 2: 4-Experiment Benchmark Dashboard ====================
with tab2:
    st.subheader("全量真机压测结果（来自 results/ 与 plots/）")
    plots_dir = ROOT / "plots"
    results_dir = ROOT / "results"

    exp_choice = st.radio(
        "选择查看的实验组",
        [
            "实验 1：物品数量 n 扩展性 (n=20~500)",
            "实验 2：背包容量 C 数值放大与松紧度",
            "实验 3：三类分布难度与强相关难例",
            "实验 4：收敛曲线、GA 消融与神经求解器泛化",
        ],
        horizontal=True,
    )

    if exp_choice.startswith("实验 1"):
        img = plots_dir / "exp1_scale_n.png"
        csv_p = results_dir / "exp1_scale_n.csv"
    elif exp_choice.startswith("实验 2"):
        img = plots_dir / "exp2_capacity.png"
        csv_p = results_dir / "exp2a_capacity_scale.csv"
    elif exp_choice.startswith("实验 3"):
        img = plots_dir / "exp3_distributions.png"
        csv_p = results_dir / "exp3_distributions.csv"
    else:
        img = plots_dir / "exp4_mechanism_and_neural.png"
        csv_p = results_dir / "exp4c_neural_generalization.csv"

    if img.exists():
        st.image(str(img), use_container_width=True)
    else:
        st.warning("尚未找到实验图表，请先运行 `python core/evaluator.py` 和 `python plot_results.py`。")

    if csv_p.exists():
        with st.expander("展开查看原始实验数据 CSV"):
            st.dataframe(pd.read_csv(csv_p), use_container_width=True)

# ==================== TAB 3: Delta Force 2D Real-World Scenario ====================
with tab3:
    st.subheader("🎮 《三角洲行动》30 件物资撤离：一维模型 vs 二维模型")
    st.write("开头 5 件小算例只考虑了占用格数；现实撤离时还受角色负重上限约束。拖动下方滑块对比两种建模方案的差异：")

    s_col1, s_col2 = st.columns(2)
    with s_col1:
        max_slots = st.slider("背包最大格数（格）", 20, 50, 35, step=1)
    with s_col2:
        max_weight = st.slider("角色负重上限（kg）", 15.0, 50.0, 30.0, step=1.0)

    comp = compare_1d_vs_2d_delta_force(max_slots=max_slots, max_weight_kg=max_weight)
    m1 = comp["model_1d"]
    m2 = comp["model_2d"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("一维模型总价值（仅看格数）", f"{m1['total_value_wan']} 万")
    k2.metric(
        "一维模型实际负重",
        f"{m1['total_weight_kg']} kg",
        delta=f"超重 {m1['overweight_kg']} kg" if not m1["feasible_under_weight_limit"] else "未超重",
        delta_color="inverse" if not m1["feasible_under_weight_limit"] else "normal",
    )
    k3.metric("二维模型总价值（格数+负重）", f"{m2['total_value_wan']} 万", delta=f"{m2['total_value_wan'] - m1['total_value_wan']} 万")
    k4.metric("二维模型占用", f"{m2['total_slots']}/{max_slots} 格 · {m2['total_weight_kg']}/{max_weight} kg")

    if not m1["feasible_under_weight_limit"]:
        st.error(
            f"单维假设失效：只按格数挑出来的方案总重 {m1['total_weight_kg']} kg，超出负重上限 {m1['overweight_kg']} kg，实际根本带不走！"
        )
    else:
        st.success("当前负重上限较宽松，一维最优解同时满足二维约束。")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**被二维模型舍弃的高重低效物资：**")
        st.write("、".join(comp["dropped_heavy_items"]) if comp["dropped_heavy_items"] else "无")
    with d2:
        st.markdown("**被二维模型换入的轻量化高价物资：**")
        st.write("、".join(comp["added_light_items"]) if comp["added_light_items"] else "无")

    # Full 30-item table with selection flags
    table_rows = []
    for idx, it in enumerate(DELTA_ITEMS_30):
        table_rows.append(
            {
                "物资名称": it.name,
                "类别": it.category,
                "占用格数": it.slots,
                "重量 (kg)": it.weight_kg,
                "价值 (万)": it.value_wan,
                "价值/格": round(it.value_wan / it.slots, 1),
                "价值/kg": round(it.value_wan / it.weight_kg, 1),
                "一维模型选中": "✅" if idx in m1["selected"] else "",
                "二维模型选中": "✅" if idx in m2["selected"] else "",
            }
        )
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)
