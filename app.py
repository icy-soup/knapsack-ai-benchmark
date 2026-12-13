from __future__ import annotations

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
    initial_sidebar_state="expanded",
)

# Compact single-screen layout CSS
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.0rem !important;
        padding-bottom: 0.5rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
    }
    header[data-testid="stHeader"] { height: 2.2rem; background: transparent; }
    .stDeployButton { display: none; }
    h1 { font-size: 1.55rem !important; margin-bottom: 0.1rem !important; padding-top: 0 !important; }
    h2, h3 { font-size: 1.05rem !important; margin-top: 0.2rem !important; margin-bottom: 0.25rem !important; }
    div[data-testid="stTabs"] button { padding-top: 0.3rem; padding-bottom: 0.3rem; }
    div[data-testid="stMetricValue"] { font-size: 1.35rem !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_neural_solver() -> NeuralKnapsackSolver:
    solver = NeuralKnapsackSolver(auto_train=True)
    # Warm up CUDA/CPU forward pass so first-click timing reflects true inference speed
    solver.solve([10, 20, 30], [15, 25, 40], 35)
    return solver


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


# ==================== Sidebar Controls (for Tab 1) ====================
with st.sidebar:
    st.markdown("### 算例配置（单实例对比）")
    preset = st.selectbox(
        "算例类型",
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
        cap_ratio = st.slider("容量占比 C / Σw", 0.1, 0.9, 0.5, step=0.05)
        w_scale = st.select_slider("重量量级 R", options=[20, 100, 500, 2000, 10000], value=100)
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

    st.caption(f"n = {inst.n} | 容量 C = {inst.capacity} | 总重 = {sum(inst.weights)}")

    registry = build_solver_registry()
    chosen_algs = st.multiselect(
        "对比算法",
        list(registry.keys()),
        default=["Greedy", "DP", "BranchAndBound", "HillClimbing", "SA", "GA_Repair", "BPSO", "Neural_Attention"],
    )
    run_btn = st.button("🚀 运行对比", type="primary", use_container_width=True)


# ==================== Compact Header & Tabs ====================
st.markdown("# 🎒 背包优化问题多算法实验台  <span style='font-size:0.85rem;color:#666;font-weight:normal;'>《人工智能基础》题目 34</span>", unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs([
    "⚡ 单实例在线对比",
    "📊 四组基准实验总览",
    "🎮 《三角洲行动》二维实战",
])

# ==================== TAB 1: Single-Screen Arena ====================
with tab1:
    if run_btn or "last_arena_results" not in st.session_state:
        results = [registry[name].solve_instance(inst) for name in chosen_algs]
        st.session_state["last_arena_results"] = (inst, results)

    cur_inst, results = st.session_state["last_arena_results"]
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
                "Gap (%)": round(gap, 3) if pd.notna(gap) else None,
                "耗时 (ms)": round(r.elapsed_ms, 3),
                "件数": len(r.selected),
            }
        )
    df_res = pd.DataFrame(rows)
    st.dataframe(df_res, use_container_width=True, hide_index=True, height=min(35 * len(df_res) + 38, 285))

    # Three compact charts side-by-side in 1 row
    c1, c2, c3 = st.columns(3)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(4.4, 2.8))
        valid_df = df_res.dropna(subset=["总价值"])
        ax1.barh(valid_df["算法"], valid_df["总价值"], color="#2B6CB0")
        ax1.set_xlabel("总价值", fontsize=8.5)
        ax1.set_title("求解总价值", fontsize=9.5, fontweight="bold")
        ax1.tick_params(labelsize=8)
        ax1.grid(True, axis="x", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(4.4, 2.8))
        ax2.barh(df_res["算法"], df_res["耗时 (ms)"], color="#DD6B20")
        ax2.set_xscale("log")
        ax2.set_xlabel("耗时 (ms，对数轴)", fontsize=8.5)
        ax2.set_title("运行耗时", fontsize=9.5, fontweight="bold")
        ax2.tick_params(labelsize=8)
        ax2.grid(True, axis="x", linestyle="--", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    with c3:
        fig3, ax3 = plt.subplots(figsize=(4.4, 2.8))
        iter_results = [r for r in results if len(r.history) > 1]
        if iter_results:
            for r in iter_results:
                ax3.plot(r.history, linewidth=1.8, label=r.algorithm)
            ax3.axhline(ref_opt, color="#111111", linestyle="--", linewidth=1, label=f"最优({ref_opt:.0f})")
            ax3.set_xlabel("迭代步数", fontsize=8.5)
            ax3.set_title("迭代收敛曲线", fontsize=9.5, fontweight="bold")
            ax3.tick_params(labelsize=8)
            ax3.grid(True, linestyle="--", alpha=0.3)
            ax3.legend(fontsize=7, loc="lower right")
        else:
            ax3.text(0.5, 0.5, "勾选迭代算法可看收敛曲线", ha="center", va="center", fontsize=9)
            ax3.axis("off")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

# ==================== TAB 2: 4-Experiment Benchmark Dashboard ====================
with tab2:
    plots_dir = ROOT / "plots"
    results_dir = ROOT / "results"

    exp_choice = st.radio(
        "选择实验组",
        [
            "实验 1：物品数量 n 扩展性",
            "实验 2：背包容量 C 变化",
            "实验 3：三类分布难度",
            "实验 4：收敛 / GA消融 / 神经泛化",
        ],
        horizontal=True,
        label_visibility="collapsed",
    )

    if exp_choice.startswith("实验 1"):
        img, csv_p = plots_dir / "exp1_scale_n.png", results_dir / "exp1_scale_n.csv"
    elif exp_choice.startswith("实验 2"):
        img, csv_p = plots_dir / "exp2_capacity.png", results_dir / "exp2a_capacity_scale.csv"
    elif exp_choice.startswith("实验 3"):
        img, csv_p = plots_dir / "exp3_distributions.png", results_dir / "exp3_distributions.csv"
    else:
        img, csv_p = plots_dir / "exp4_mechanism_and_neural.png", results_dir / "exp4c_neural_generalization.csv"

    if img.exists():
        st.image(str(img), use_container_width=True)
    else:
        st.warning("尚未找到实验图表，请先运行 `python core/evaluator.py` 和 `python plot_results.py`。")

    if csv_p.exists():
        with st.expander("查看原始实验数据 CSV"):
            st.dataframe(pd.read_csv(csv_p), use_container_width=True, height=240)

# ==================== TAB 3: Delta Force 2D Real-World Scenario ====================
with tab3:
    s_col1, s_col2, m_col = st.columns([1, 1, 2.2])
    with s_col1:
        max_slots = st.slider("背包最大格数（格）", 20, 50, 35, step=1)
    with s_col2:
        max_weight = st.slider("角色负重上限（kg）", 15.0, 50.0, 30.0, step=1.0)

    comp = compare_1d_vs_2d_delta_force(max_slots=max_slots, max_weight_kg=max_weight)
    m1, m2 = comp["model_1d"], comp["model_2d"]

    with m_col:
        k1, k2, k3 = st.columns(3)
        k1.metric("一维总价值", f"{m1['total_value_wan']} 万", delta=f"重 {m1['total_weight_kg']}kg", delta_color="off")
        k2.metric(
            "一维超重情况",
            f"+{m1['overweight_kg']} kg" if not m1["feasible_under_weight_limit"] else "未超重",
            delta="带不走" if not m1["feasible_under_weight_limit"] else "可行",
            delta_color="inverse" if not m1["feasible_under_weight_limit"] else "normal",
        )
        k3.metric("二维可行最优", f"{m2['total_value_wan']} 万", delta=f"{m2['total_slots']}格 / {m2['total_weight_kg']}kg", delta_color="off")

    diff_txt = (
        f"**舍弃高重物资**：{'、'.join(comp['dropped_heavy_items']) if comp['dropped_heavy_items'] else '无'}  |  "
        f"**换入轻量化物资**：{'、'.join(comp['added_light_items']) if comp['added_light_items'] else '无'}"
    )
    if not m1["feasible_under_weight_limit"]:
        st.warning(f"单维模型超重 {m1['overweight_kg']} kg（不可行） — {diff_txt}")
    else:
        st.success(f"当前负重宽松，一维与二维最优解一致 — {diff_txt}")

    table_rows = [
        {
            "物资名称": it.name,
            "类别": it.category,
            "格数": it.slots,
            "重量(kg)": it.weight_kg,
            "价值(万)": it.value_wan,
            "价值/格": round(it.value_wan / it.slots, 1),
            "价值/kg": round(it.value_wan / it.weight_kg, 1),
            "一维选中": "✅" if idx in m1["selected"] else "",
            "二维选中": "✅" if idx in m2["selected"] else "",
        }
        for idx, it in enumerate(DELTA_ITEMS_30)
    ]
    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True, height=340)
