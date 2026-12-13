from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from core.base import BaseSolver, SolveResult
from core.dataset import generate_instance
from solvers.exact import DPSolver


def build_item_features(weights: List[int], values: List[int], capacity: int) -> np.ndarray:
    """Construct scale-invariant per-item features of shape (n, 5)."""
    w = np.asarray(weights, dtype=np.float32)
    v = np.asarray(values, dtype=np.float32)
    cap = max(float(capacity), 1.0)
    sum_w = max(float(np.sum(w)), 1.0)
    max_v = max(float(np.max(v)), 1.0)
    density = v / np.maximum(w, 1e-6)
    max_d = max(float(np.max(density)), 1e-6)
    mean_d = float(np.mean(density))
    std_d = max(float(np.std(density)), 1e-6)

    feats = np.stack(
        [
            w / cap,
            v / max_v,
            density / max_d,
            w / sum_w,
            (density - mean_d) / std_d,
        ],
        axis=-1,
    )
    return feats.astype(np.float32)


class SetAttentionNet(nn.Module):
    """Lightweight permutation-equivariant Transformer encoder for variable-n knapsack."""

    def __init__(self, in_dim: int = 5, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=0.1,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.encoder(h)
        logits = self.head(h).squeeze(-1)
        return logits


def train_neural_solver(
    save_path: str | Path,
    n_train_items: int = 50,
    num_samples: int = 600,
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[SetAttentionNet, List[float]]:
    """Generate DP-labeled uncorrelated instances (n=50) and train SetAttentionNet."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dp_solver = DPSolver()
    X_list = []
    Y_list = []
    for idx in range(num_samples):
        inst = generate_instance(
            n=n_train_items,
            dist_type="uncorrelated",
            capacity_ratio=0.5,
            weight_scale=100,
            seed=10000 + idx,
        )
        res = dp_solver.solve_instance(inst)
        feats = build_item_features(inst.weights, inst.values, inst.capacity)
        label = np.zeros(n_train_items, dtype=np.float32)
        label[res.selected] = 1.0
        X_list.append(feats)
        Y_list.append(label)

    X = torch.tensor(np.stack(X_list, axis=0), dtype=torch.float32, device=device)
    Y = torch.tensor(np.stack(Y_list, axis=0), dtype=torch.float32, device=device)

    model = SetAttentionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()

    losses: List[float] = []
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(num_samples, device=device)
        epoch_loss = 0.0
        steps = 0
        for start in range(0, num_samples, batch_size):
            batch_idx = perm[start : start + batch_size]
            xb = X[batch_idx]
            yb = Y[batch_idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            steps += 1
        losses.append(epoch_loss / max(steps, 1))

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_train_items": n_train_items,
            "train_losses": losses,
        },
        save_path,
    )
    model.eval()
    return model, losses


class NeuralKnapsackSolver(BaseSolver):
    """Lightweight Set-Attention Neural Solver with probability-ranked greedy decoding."""

    name = "Neural_Attention"

    def __init__(self, weights_path: str | Path | None = None, auto_train: bool = True):
        default_path = Path(__file__).resolve().parent.parent / "weights" / "neural_kp50.pt"
        self.weights_path = Path(weights_path) if weights_path else default_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SetAttentionNet().to(self.device)
        self.train_losses: List[float] = []

        if self.weights_path.exists():
            ckpt = torch.load(self.weights_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(ckpt["state_dict"])
            self.train_losses = ckpt.get("train_losses", [])
            self.model.eval()
        elif auto_train:
            self.model, self.train_losses = train_neural_solver(self.weights_path)
            self.model.to(self.device)
            self.model.eval()

    @torch.no_grad()
    def solve(
        self,
        weights: List[int],
        values: List[int],
        capacity: int,
        **kwargs: Any,
    ) -> SolveResult:
        t0 = time.perf_counter()
        feats = build_item_features(weights, values, capacity)
        x = torch.tensor(feats, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits = self.model(x).squeeze(0)
        probs = torch.sigmoid(logits).cpu().numpy()

        # Probability-ranked feasible decoding
        order = np.argsort(-probs)
        selected: List[int] = []
        total_w = 0
        total_v = 0
        for idx in order:
            i = int(idx)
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
            meta={"device": str(self.device)},
        )
