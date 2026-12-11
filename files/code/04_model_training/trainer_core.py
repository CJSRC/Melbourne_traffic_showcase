"""Building blocks of the day-level traffic model, imported by train_model.py.

The 96 interval columns and the 14 holiday feature names, lag-row lookup, the temporal
convolution block, the GEH-oriented and hourly losses, reconstruction of volumes from the
log-ratio target, the search for the blend weight against the day-of-week profile, graph
smoothing over the intersection adjacency and the search for its strength (both chosen on the
validation years), and adjacency loading.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from experiment_metrics import evaluate_regression_arrays

SLOT_COUNT = 96
SLOT_COLS = [f"V{slot:02d}" for slot in range(SLOT_COUNT)]
HOLIDAY_FEATURE_COLS = [
    "is_public_holiday",
    "is_restricted_trading_day",
    "is_holiday_eve",
    "is_day_before_holiday",
    "is_melbourne_cup",
    "is_afl_grand_final_friday",
    "is_easter_period",
    "is_christmas_period",
    "is_new_year_period",
    "is_australia_day",
    "is_labour_day",
    "is_anzac_day",
    "is_monarch_birthday",
    "is_oneoff_national_event",
]


def build_lag_row_indices(wide: pd.DataFrame, lags: list[int]) -> dict[int, np.ndarray]:
    anchor = wide[["SITE_NO", "date"]].copy()
    anchor["row_idx"] = np.arange(len(anchor), dtype=np.int32)
    out: dict[int, np.ndarray] = {}
    for lag in lags:
        shifted = anchor.rename(columns={"date": "lag_date", "row_idx": f"lag_{lag}_row_idx"})
        query = anchor[["SITE_NO", "date"]].copy()
        query["lag_date"] = query["date"] - pd.to_timedelta(lag, unit="D")
        merged = query.merge(shifted[["SITE_NO", "lag_date", f"lag_{lag}_row_idx"]], on=["SITE_NO", "lag_date"], how="left")
        out[lag] = merged[f"lag_{lag}_row_idx"].fillna(-1).to_numpy(dtype=np.int32)
    return out


def resolve_lag_vector(
    values: np.ndarray,
    lag_row_indices: dict[int, np.ndarray],
    row_idx: int,
    fallback: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lag_vectors: list[np.ndarray] = []
    for lag in (1, 7, 14):
        prev_idx = int(lag_row_indices[lag][row_idx]) if lag in lag_row_indices else -1
        if prev_idx >= 0:
            prev = values[prev_idx].astype(np.float32)
            prev = np.where(np.isfinite(prev), prev, fallback).astype(np.float32)
            lag_vectors.append(prev)
        else:
            lag_vectors.append(fallback.astype(np.float32, copy=True))
    lag1, lag7, lag14 = lag_vectors
    lag_mean = (0.5 * (lag1 + lag7)).astype(np.float32)
    same_dow_mean = ((lag7 + lag14) / 2.0).astype(np.float32)
    return lag1, lag7, lag14, lag_mean, same_dow_mean


class TemporalConvBlock(nn.Module):
    def __init__(self, hidden_dim: int, kernel_size: int, dilation: int, dropout: float):
        super().__init__()
        padding = dilation * (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.GroupNorm(1, hidden_dim)
        self.norm2 = nn.GroupNorm(1, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        h = self.dropout(self.act(self.norm1(self.conv1(x))))
        h = self.dropout(self.act(self.norm2(self.conv2(h))))
        return self.act(h + residual)


def geh_surrogate(y_true: torch.Tensor, y_pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    yt = y_true * 4.0
    yp = torch.clamp(y_pred, min=0.0) * 4.0
    denom = torch.clamp(yt + yp, min=1e-4)
    geh = torch.sqrt(torch.clamp((2.0 * (yp - yt) ** 2) / denom, min=0.0))
    return (geh * mask).sum() / mask.sum().clamp_min(1.0)


def hourly_huber_loss(y_true: torch.Tensor, y_pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    batch_size = y_true.shape[0]
    yt = y_true.view(batch_size, 24, 4).sum(dim=-1)
    yp = torch.clamp(y_pred, min=0.0).view(batch_size, 24, 4).sum(dim=-1)
    valid = (mask.view(batch_size, 24, 4).sum(dim=-1) > 0).float()
    diff = torch.abs(yp - yt)
    delta = 80.0
    huber = torch.where(diff <= delta, 0.5 * diff * diff / delta, diff - 0.5 * delta)
    return (huber * valid).sum() / valid.sum().clamp_min(1.0)


def reconstruct_flow(
    raw_output: torch.Tensor,
    base: torch.Tensor,
    target_mode: str,
) -> torch.Tensor:
    if target_mode == "residual":
        return torch.clamp(base + raw_output, min=0.0)
    if target_mode == "log_flow":
        return torch.clamp(torch.expm1(torch.clamp(raw_output, min=-6.0, max=6.0)), min=0.0)
    if target_mode == "log_ratio":
        return torch.clamp(
            torch.expm1(torch.log1p(torch.clamp(base, min=0.0)) + torch.clamp(raw_output, min=-6.0, max=6.0)),
            min=0.0,
        )
    raise ValueError(f"Unknown target_mode: {target_mode}")


def best_blend_with_base(y_true: np.ndarray, y_pred: np.ndarray, base: np.ndarray,
                        alpha_min: float = 0.60, alpha_max: float = 1.10
                        ) -> tuple[np.ndarray, dict[str, float]]:
    """Pick the blend weight against the day-of-week base that scores best on validation (step 0.05)."""
    best = None
    best_score = None
    best_params = {"blend_alpha": 1.0}
    steps = max(2, int(round((alpha_max - alpha_min) / 0.05)) + 1)
    for alpha in np.linspace(alpha_min, alpha_max, num=steps):
        cand = np.clip(alpha * y_pred + (1.0 - alpha) * base, 0.0, None)
        metrics = evaluate_regression_arrays(y_true, cand, geh_scale_factor=4.0)
        score = (metrics["GEH_median"], metrics["MAE"])
        if best_score is None or score < best_score:
            best_score = score
            best = cand
            best_params = {"blend_alpha": float(alpha)}
    assert best is not None
    return best.astype(np.float32), best_params


def apply_graph_smoothing(
    pred_df: pd.DataFrame,
    *,
    adjacency: np.ndarray,
    site_ids: list[int],
    alpha: float,
) -> np.ndarray:
    site_to_pos = {site: idx for idx, site in enumerate(site_ids)}
    df = pred_df.copy()
    df["site_pos"] = df["SITE_NO"].map(site_to_pos).astype(int)
    out = np.zeros(len(df), dtype=np.float32)
    for _, group in df.groupby(["date", "slot_idx"], sort=False):
        order = np.argsort(group["site_pos"].to_numpy(dtype=np.int32))
        grp = group.iloc[order]
        pos = grp["site_pos"].to_numpy(dtype=np.int32)
        pred_vec = grp["y_pred"].to_numpy(dtype=np.float32)
        smoothed = pred_vec.copy()
        smoothed = (1.0 - alpha) * pred_vec + alpha * adjacency[np.ix_(pos, pos)] @ pred_vec
        out[grp.index.to_numpy(dtype=np.int64)] = np.clip(smoothed, 0.0, None)
    return out


def _smoothing_layout(pred_df: pd.DataFrame, site_ids: list[int]):
    """Row-to-(date-slot group, site) placement, built once and shared by every alpha in the search."""
    site_to_pos = {site: idx for idx, site in enumerate(site_ids)}
    pos = pred_df["SITE_NO"].map(site_to_pos).to_numpy()
    group = pd.factorize(pd.MultiIndex.from_arrays(
        [pred_df["date"].to_numpy(), pred_df["slot_idx"].to_numpy()]), sort=False)[0]
    dense = np.zeros((int(group.max()) + 1, len(site_ids)), dtype=np.float32)
    dense[group, pos.astype(np.int64)] = pred_df["y_pred"].to_numpy(dtype=np.float32)
    return group, pos.astype(np.int64), dense


def best_graph_smoothing(
    pred_df: pd.DataFrame,
    *,
    adjacency: np.ndarray,
    site_ids: list[int],
) -> tuple[np.ndarray, dict[str, float]]:
    best = pred_df["y_pred"].to_numpy(dtype=np.float32)
    best_score = evaluate_regression_arrays(pred_df["y_true"], best, geh_scale_factor=4.0)
    best_params = {"graph_alpha": 0.0}
    group, pos, dense = _smoothing_layout(pred_df, site_ids)
    neighbour = dense @ adjacency.T.astype(np.float32)
    for alpha in np.linspace(0.05, 0.45, num=9):
        cand = np.clip(((1.0 - float(alpha)) * dense
                        + float(alpha) * neighbour)[group, pos], 0.0, None)
        metrics = evaluate_regression_arrays(pred_df["y_true"], cand, geh_scale_factor=4.0)
        score = (metrics["GEH_median"], metrics["MAE"])
        best_current = (best_score["GEH_median"], best_score["MAE"])
        if score < best_current:
            best = cand
            best_score = metrics
            best_params = {"graph_alpha": float(alpha)}
    return best.astype(np.float32), best_params


def gradients_are_finite(model: nn.Module) -> bool:
    for param in model.parameters():
        if param.grad is None:
            continue
        if not torch.isfinite(param.grad).all():
            return False
    return True


def load_adjacency_from_csv(adjacency_csv: Path, site_ids: list[int]) -> np.ndarray:
    df = pd.read_csv(adjacency_csv, index_col=0)
    df.index = df.index.astype(int)
    df.columns = df.columns.astype(int)
    df = df.reindex(index=site_ids, columns=site_ids).fillna(0.0)
    arr = df.to_numpy(dtype=np.float32)
    row_sums = arr.sum(axis=1, keepdims=True)
    row_sums[row_sums <= 1e-6] = 1.0
    return arr / row_sums
