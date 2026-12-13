# 背包优化问题多算法对比与交互实验台

《人工智能基础》期末大作业（题目 34：背包优化问题）。项目完整实现了精确算法、局部搜索、元启发式、群体智能与轻量学习型 AI 共 9 种求解方法，提供四组标准化对比实验、高清出图脚本、Streamlit 交互式实验台，以及《三角洲行动》30 件物资二维约束实战对比。

## 目录结构

```text
knapsack_project/
├── core/
│   ├── base.py           # 统一接口 BaseSolver / SolveResult / KnapsackInstance
│   ├── dataset.py        # 数据生成器（不相关 / 弱相关 / 强相关 / 贪心反例 / 三角洲算例）
│   └── evaluator.py      # 一键运行全部 4 组基准实验并导出 results/*.csv
├── solvers/
│   ├── exact.py          # Greedy, DP (一维压缩), BranchAndBound, HillClimbing
│   ├── metaheuristic.py  # SA, GA_Repair, GA_Penalty, BPSO
│   └── neural.py         # PyTorch Set-Attention 轻量神经求解器
├── scenario/
│   └── real_world.py     # 《三角洲行动》30 件物资一维 vs 二维（格数+负重）对比
├── weights/              # 预训练轻量模型权重 neural_kp50.pt
├── results/              # 实测 CSV 数据与 summary.json
├── plots/                # 自动生成的高清实验对比图
├── plot_results.py       # 统一画图脚本
└── app.py                # Streamlit 交互式实验台
```

## 快速运行

安装依赖：

```bash
pip install -r requirements.txt
```

1. 一键复现全部 4 组实验并生成图表：

```bash
python core/evaluator.py
python plot_results.py
```

2. 启动交互式可视化实验台：

```bash
streamlit run app.py
```
