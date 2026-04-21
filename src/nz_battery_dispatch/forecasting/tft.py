"""Compact Temporal Fusion Transformer for quantile electricity-price forecasting.

A faithful but compact implementation of the key TFT ideas from Lim et al. 2021:
    - gated residual network (GRN)
    - variable selection network (VSN) for observed inputs
    - LSTM encoder over historical inputs
    - multi-head self-attention over encoded sequence
    - per-quantile output heads trained with pinball loss

Design choices vs the full paper:
    - single forecast horizon (t+1) since the dispatch policy consumes one-step
      probabilistic forecasts
    - no static covariates network (we forecast one region at a time; region
      identity is implicit). The VSN still gates observed inputs.
    - no separate "known future" input branch (simplified for this use case)

The module plugs into the same ``QuantileForecastModel`` interface as the
gradient-boosted baseline, so the rest of the pipeline (orchestration, SQL,
monitoring, backtester, ablation) does not change.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from nz_battery_dispatch.forecasting.interfaces import QuantileForecastModel


# ----------------------------- model building blocks ----------------------------- #


class GatedResidualNetwork(nn.Module):
    """GRN from Lim et al.: Dense → ELU → Dense → GLU → Add & LayerNorm."""

    def __init__(self, in_dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.gate = nn.Linear(hidden_dim, hidden_dim * 2)
        self.skip = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()
        self.layer_norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        h = torch.nn.functional.elu(self.fc1(x))
        h = self.fc2(self.dropout(h))
        gated = self.gate(h)
        a, b = gated.chunk(2, dim=-1)
        h = a * torch.sigmoid(b)
        return self.layer_norm(self.skip(x) + h)


class VariableSelectionNetwork(nn.Module):
    """Per-feature GRN + softmax attention over features."""

    def __init__(self, n_features: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        self.n_features = n_features
        self.feature_grns = nn.ModuleList(
            [GatedResidualNetwork(1, hidden_dim, dropout) for _ in range(n_features)]
        )
        self.selection_grn = GatedResidualNetwork(n_features, hidden_dim, dropout)
        self.selection_head = nn.Linear(hidden_dim, n_features)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        # x shape: (batch, time, n_features)
        feat_reps = []
        for i, grn in enumerate(self.feature_grns):
            feat_reps.append(grn(x[..., i : i + 1]))  # (B, T, H)
        stacked = torch.stack(feat_reps, dim=-2)  # (B, T, n_features, H)

        weights = self.selection_head(self.selection_grn(x))  # (B, T, n_features)
        weights = torch.softmax(weights, dim=-1).unsqueeze(-1)  # (B, T, n_features, 1)

        combined = (weights * stacked).sum(dim=-2)  # (B, T, H)
        return combined, weights.squeeze(-1)  # return weights for interpretability


# --------------------------------- main module --------------------------------- #


@dataclass
class TFTConfig:
    hidden_dim: int = 32
    n_heads: int = 2
    n_layers: int = 1
    encoder_len: int = 24
    dropout: float = 0.1
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    learning_rate: float = 1e-3
    batch_size: int = 128
    max_epochs: int = 15
    patience: int = 3
    seed: int = 42


class TemporalFusionTransformerModule(nn.Module):
    def __init__(self, n_features: int, config: TFTConfig):
        super().__init__()
        self.config = config
        self.vsn = VariableSelectionNetwork(n_features, config.hidden_dim, config.dropout)
        self.lstm = nn.LSTM(
            input_size=config.hidden_dim,
            hidden_size=config.hidden_dim,
            num_layers=config.n_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.lstm_grn = GatedResidualNetwork(config.hidden_dim, config.hidden_dim, config.dropout)
        self.attention = nn.MultiheadAttention(
            embed_dim=config.hidden_dim,
            num_heads=config.n_heads,
            dropout=config.dropout,
            batch_first=True,
        )
        self.attn_grn = GatedResidualNetwork(config.hidden_dim, config.hidden_dim, config.dropout)
        self.output_heads = nn.ModuleList(
            [nn.Linear(config.hidden_dim, 1) for _ in config.quantiles]
        )

    def forward(self, x: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        # x: (B, T, F)
        v, var_weights = self.vsn(x)  # (B, T, H), (B, T, F)
        h, _ = self.lstm(v)
        h = self.lstm_grn(h + v)  # residual
        attn_out, attn_weights = self.attention(h, h, h)
        h = self.attn_grn(h + attn_out)
        # Use the last time step to predict t+1
        last = h[:, -1, :]
        preds = torch.cat([head(last) for head in self.output_heads], dim=-1)  # (B, Q)
        return preds, {"var_weights": var_weights, "attn_weights": attn_weights}


# --------------------------------- loss & data --------------------------------- #


def pinball_loss(pred: Tensor, target: Tensor, quantiles: tuple[float, ...]) -> Tensor:
    # pred: (B, Q), target: (B, 1)
    target_exp = target.expand_as(pred)
    diff = target_exp - pred
    qs = torch.tensor(quantiles, device=pred.device, dtype=pred.dtype).unsqueeze(0)
    loss = torch.maximum(qs * diff, (qs - 1) * diff)
    return loss.mean()


def _build_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str,
    encoder_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding windows. Returns (X, y, timestamps)."""
    df = df.sort_values("timestamp").reset_index(drop=True)
    df = df.dropna(subset=feature_cols + [target_col])
    features = df[feature_cols].to_numpy(dtype=np.float32)
    targets = df[target_col].to_numpy(dtype=np.float32)
    ts = df["timestamp"].to_numpy()
    n = len(df)
    if n <= encoder_len:
        return (
            np.empty((0, encoder_len, len(feature_cols)), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty(0),
        )
    X_windows: list[np.ndarray] = []
    y_values: list[float] = []
    ts_values: list = []
    for i in range(encoder_len, n):
        X_windows.append(features[i - encoder_len : i])
        y_values.append(targets[i - 1])  # t+1 relative to the last step of the window
        ts_values.append(ts[i - 1])
    X = np.stack(X_windows, axis=0)
    y = np.asarray(y_values, dtype=np.float32).reshape(-1, 1)
    ts_out = np.asarray(ts_values)
    return X, y, ts_out


# --------------------------------- public model --------------------------------- #


@dataclass
class FeatureScaler:
    mean: np.ndarray = field(default_factory=lambda: np.zeros(0))
    std: np.ndarray = field(default_factory=lambda: np.ones(0))

    def fit(self, X: np.ndarray) -> None:
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(axis=0)
        self.std = flat.std(axis=0)
        self.std = np.where(self.std < 1e-6, 1.0, self.std)

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean) / self.std


class TFTForecaster(QuantileForecastModel):
    """Drop-in replacement for ``QuantileGBRForecaster`` using a compact TFT."""

    def __init__(self, config: TFTConfig | None = None):
        self.config = config or TFTConfig()
        self.feature_cols: list[str] = []
        self.target_col: str = ""
        self.scaler = FeatureScaler()
        self.module: TemporalFusionTransformerModule | None = None
        self.device = torch.device("cpu")

    def fit(self, df: pd.DataFrame, feature_cols: Iterable[str], target_col: str) -> None:
        torch.manual_seed(self.config.seed)
        self.feature_cols = list(feature_cols)
        self.target_col = target_col
        X, y, _ = _build_windows(df, self.feature_cols, target_col, self.config.encoder_len)
        if len(X) == 0:
            raise ValueError(
                f"Not enough rows to build a window of length {self.config.encoder_len}"
            )

        # 90/10 train/val split inside the provided training frame.
        n_val = max(1, int(len(X) * 0.1))
        X_train, X_val = X[:-n_val], X[-n_val:]
        y_train, y_val = y[:-n_val], y[-n_val:]

        self.scaler.fit(X_train)
        X_train = self.scaler.transform(X_train).astype(np.float32)
        X_val = self.scaler.transform(X_val).astype(np.float32)

        self.module = TemporalFusionTransformerModule(
            n_features=len(self.feature_cols), config=self.config
        ).to(self.device)
        optimiser = torch.optim.Adam(self.module.parameters(), lr=self.config.learning_rate)

        X_tr_t = torch.from_numpy(X_train)
        y_tr_t = torch.from_numpy(y_train)
        X_val_t = torch.from_numpy(X_val)
        y_val_t = torch.from_numpy(y_val)

        best_val = math.inf
        bad_epochs = 0
        best_state: dict[str, Tensor] | None = None

        for epoch in range(self.config.max_epochs):
            self.module.train()
            perm = torch.randperm(len(X_tr_t))
            losses: list[float] = []
            for start in range(0, len(X_tr_t), self.config.batch_size):
                idx = perm[start : start + self.config.batch_size]
                xb = X_tr_t[idx]
                yb = y_tr_t[idx]
                preds, _ = self.module(xb)
                loss = pinball_loss(preds, yb, self.config.quantiles)
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module.parameters(), 1.0)
                optimiser.step()
                losses.append(float(loss.item()))

            self.module.eval()
            with torch.no_grad():
                val_preds, _ = self.module(X_val_t)
                val_loss = float(pinball_loss(val_preds, y_val_t, self.config.quantiles).item())
            if val_loss < best_val - 1e-4:
                best_val = val_loss
                bad_epochs = 0
                best_state = {k: v.detach().clone() for k, v in self.module.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.config.patience:
                    break

        if best_state is not None:
            self.module.load_state_dict(best_state)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.module is None:
            raise RuntimeError("TFTForecaster.predict() called before fit().")
        X, _, ts_values = _build_windows(
            df, self.feature_cols, self.target_col, self.config.encoder_len
        )
        out = df.copy()
        if len(X) == 0:
            for q in self.config.quantiles:
                out[f"pred_p{int(q * 100)}"] = np.nan
            out["interval_width"] = np.nan
            return out
        X = self.scaler.transform(X).astype(np.float32)
        X_t = torch.from_numpy(X)
        self.module.eval()
        with torch.no_grad():
            preds, _ = self.module(X_t)
        preds_np = preds.numpy()
        preds_np = np.sort(preds_np, axis=1)  # enforce monotonic quantiles

        quantile_df = pd.DataFrame(
            {
                "timestamp": ts_values,
                "pred_p10": preds_np[:, 0],
                "pred_p50": preds_np[:, 1],
                "pred_p90": preds_np[:, 2],
            }
        )
        quantile_df["interval_width"] = quantile_df["pred_p90"] - quantile_df["pred_p10"]
        merged = out.merge(quantile_df, on="timestamp", how="left")
        return merged

    # -------- interpretability -------- #

    def variable_importance(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return mean variable-selection weight per feature across recent windows."""
        if self.module is None:
            raise RuntimeError("variable_importance() called before fit().")
        X, _, _ = _build_windows(
            df, self.feature_cols, self.target_col, self.config.encoder_len
        )
        if len(X) == 0:
            return pd.DataFrame({"feature": self.feature_cols, "importance": 0.0})
        X = self.scaler.transform(X).astype(np.float32)
        self.module.eval()
        with torch.no_grad():
            _, aux = self.module(torch.from_numpy(X))
            weights = aux["var_weights"].mean(dim=(0, 1)).cpu().numpy()
        imp = pd.DataFrame({"feature": self.feature_cols, "importance": weights})
        imp = imp.sort_values("importance", ascending=False).reset_index(drop=True)
        imp["importance_rank"] = np.arange(1, len(imp) + 1)
        return imp

    # -------- persistence -------- #

    def save(self, path: str | Path) -> None:
        if self.module is None:
            raise RuntimeError("save() called before fit().")
        payload = {
            "config": self.config,
            "feature_cols": self.feature_cols,
            "target_col": self.target_col,
            "scaler_mean": self.scaler.mean,
            "scaler_std": self.scaler.std,
            "state_dict": self.module.state_dict(),
        }
        torch.save(payload, str(path))

    @classmethod
    def load(cls, path: str | Path) -> "TFTForecaster":
        payload = torch.load(str(path), weights_only=False)
        obj = cls(payload["config"])
        obj.feature_cols = payload["feature_cols"]
        obj.target_col = payload["target_col"]
        obj.scaler.mean = payload["scaler_mean"]
        obj.scaler.std = payload["scaler_std"]
        obj.module = TemporalFusionTransformerModule(
            n_features=len(obj.feature_cols), config=obj.config
        )
        obj.module.load_state_dict(payload["state_dict"])
        obj.module.eval()
        return obj
