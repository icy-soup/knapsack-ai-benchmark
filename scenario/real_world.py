from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

from solvers.exact import DPSolver


@dataclass
class DeltaItem:
    name: str
    category: str
    slots: int       # 占用格数
    weight_kg: float # 重量（kg）
    value_wan: int   # 价值（万哈夫币）


# 30-item realistic Delta Force evacuation loot pool
# Note: Heavy industrial/military items (e.g., batteries, armor, tank modules) have high value/slot
# but very high weight_kg, creating a genuine conflict between 1D (slots only) and 2D (slots + weight).
DELTA_ITEMS_30: List[DeltaItem] = [
    DeltaItem("动力电池组", "能源", 12, 18.5, 180),
    DeltaItem("云存储阵列", "电子", 6, 4.2, 145),
    DeltaItem("摄影机", "电子", 4, 2.8, 65),
    DeltaItem("珠宝头冠", "工艺", 3, 0.9, 58),
    DeltaItem("显卡", "电子", 2, 1.4, 42),
    DeltaItem("非洲之心", "工艺", 1, 0.3, 120),
    DeltaItem("军用炮弹", "军工", 6, 14.0, 118),
    DeltaItem("装甲电池", "能源", 9, 16.5, 152),
    DeltaItem("高速固态硬盘", "电子", 1, 0.2, 36),
    DeltaItem("黄金怀表", "工艺", 1, 0.4, 34),
    DeltaItem("卫星通信仪", "军工", 4, 5.5, 88),
    DeltaItem("碳纤维板", "材料", 4, 1.6, 52),
    DeltaItem("军用雷达模块", "军工", 6, 9.8, 126),
    DeltaItem("加密U盘", "情报", 1, 0.1, 48),
    DeltaItem("高纯度金条", "工艺", 2, 4.5, 76),
    DeltaItem("便携医疗箱", "医疗", 4, 3.2, 60),
    DeltaItem("微型反应堆", "能源", 6, 12.8, 148),
    DeltaItem("无人机飞控", "电子", 2, 0.8, 49),
    DeltaItem("光学瞄准镜", "配件", 2, 1.1, 44),
    DeltaItem("古董花瓶", "工艺", 4, 2.6, 72),
    DeltaItem("钛合金气瓶", "材料", 6, 11.5, 96),
    DeltaItem("激光测距仪", "军工", 2, 0.9, 46),
    DeltaItem("情报文件夹", "情报", 2, 0.5, 55),
    DeltaItem("防弹插板(6级)", "装备", 6, 8.6, 108),
    DeltaItem("高级咖啡豆", "日用", 2, 1.2, 26),
    DeltaItem("工业伺服电机", "材料", 4, 7.8, 68),
    DeltaItem("精密示波器", "电子", 4, 4.4, 74),
    DeltaItem("名贵红酒", "日用", 2, 1.5, 31),
    DeltaItem("战术夜视仪", "装备", 2, 0.7, 64),
    DeltaItem("重型蓄电池", "能源", 8, 15.2, 132),
]


def solve_2d_dp(
    items: List[DeltaItem],
    max_slots: int = 35,
    max_weight_kg: float = 30.0,
) -> Dict[str, Any]:
    """Exact 2D 0-1 knapsack DP (discretizing weight at 0.1 kg precision)."""
    t0 = time.perf_counter()
    n = len(items)
    S = int(max_slots)
    W = int(round(max_weight_kg * 10))
    slots = [it.slots for it in items]
    weights = [int(round(it.weight_kg * 10)) for it in items]
    vals = [it.value_wan for it in items]

    dp = np.zeros((S + 1, W + 1), dtype=np.int32)
    choice = np.zeros((n, S + 1, W + 1), dtype=np.uint8)

    for i in range(n):
        si, wi, vi = slots[i], weights[i], vals[i]
        if si > S or wi > W:
            continue
        cand = dp[: S + 1 - si, : W + 1 - wi] + vi
        prev = dp[si:, wi:]
        take = cand > prev
        choice[i, si:, wi:] = take.astype(np.uint8)
        dp[si:, wi:] = np.where(take, cand, prev)

    # Traceback
    selected: List[int] = []
    cs, cw = S, W
    for i in range(n - 1, -1, -1):
        if choice[i, cs, cw] == 1:
            selected.append(i)
            cs -= slots[i]
            cw -= weights[i]
    selected.sort()

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    total_slots = sum(items[i].slots for i in selected)
    total_weight = round(sum(items[i].weight_kg for i in selected), 2)
    total_value = sum(items[i].value_wan for i in selected)
    return {
        "selected": selected,
        "selected_names": [items[i].name for i in selected],
        "total_slots": total_slots,
        "total_weight_kg": total_weight,
        "total_value_wan": total_value,
        "max_slots": max_slots,
        "max_weight_kg": max_weight_kg,
        "elapsed_ms": elapsed_ms,
    }


def compare_1d_vs_2d_delta_force(
    max_slots: int = 35,
    max_weight_kg: float = 30.0,
) -> Dict[str, Any]:
    """Compare 1D slot-only optimal selection against 2D (slots + weight) optimal selection."""
    items = DELTA_ITEMS_30
    dp1d = DPSolver()
    res1d = dp1d.solve([it.slots for it in items], [it.value_wan for it in items], max_slots)

    sel_1d = res1d.selected
    slots_1d = sum(items[i].slots for i in sel_1d)
    weight_1d = round(sum(items[i].weight_kg for i in sel_1d), 2)
    value_1d = sum(items[i].value_wan for i in sel_1d)
    feasible_in_2d = weight_1d <= max_weight_kg + 1e-9

    res2d = solve_2d_dp(items, max_slots=max_slots, max_weight_kg=max_weight_kg)

    dropped_heavy = [items[i].name for i in sel_1d if i not in res2d["selected"]]
    added_light = [items[i].name for i in res2d["selected"] if i not in sel_1d]

    return {
        "max_slots": max_slots,
        "max_weight_kg": max_weight_kg,
        "model_1d": {
            "selected": sel_1d,
            "selected_names": [items[i].name for i in sel_1d],
            "total_slots": slots_1d,
            "total_weight_kg": weight_1d,
            "total_value_wan": value_1d,
            "feasible_under_weight_limit": feasible_in_2d,
            "overweight_kg": round(max(0.0, weight_1d - max_weight_kg), 2),
            "elapsed_ms": res1d.elapsed_ms,
        },
        "model_2d": res2d,
        "dropped_heavy_items": dropped_heavy,
        "added_light_items": added_light,
    }
