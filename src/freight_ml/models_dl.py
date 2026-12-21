from __future__ import annotations

import argparse
import gc
import json
import math
import random
from dataclasses import dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from freight_ml.config import CAT_COLS, DATE_COL, ROOT_DIR, SEED, TARGET_COL
from freight_ml.data import load_raw_data
from freight_ml.features import FeaturePipeline
from freight_ml.metrics import regression_metrics, slice_diagnostics
from freight_ml.splits import (
    PREDS_DIR,
    assert_no_temporal_leakage,
    make_expanding_cv_splits,
    make_holdout_split,
    save_prediction_bundle,
)

MLRUNS_URI = f"sqlite:///{ROOT_DIR / 'mlruns' / 'mlflow.db'}"
EXPERIMENT_NAME = "freight_rate_ml"
DL_SEEDS = (42, 43, 44)
MIN_RATE = 1.0
MAX_RATE = 50_000.0


def set_seed(seed: int) -> None:
    """Propagate deterministic seed across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_cuda: bool = True) -> torch.device:
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def clear_cuda_cache() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode_target(y: np.ndarray, distance: np.ndarray, target_mode: str) -> np.ndarray:
    y_arr = np.asarray(y, dtype=np.float64)
    if target_mode == "log1p":
        return np.log1p(np.clip(y_arr, 0.0, None))
    if target_mode == "rpm":
        dist = np.maximum(np.asarray(distance, dtype=np.float64), 1.0)
        return y_arr / dist
    raise ValueError(f"Unsupported target_mode: {target_mode!r}")


def decode_target(pred: np.ndarray, distance: np.ndarray, target_mode: str) -> np.ndarray:
    p = np.asarray(pred, dtype=np.float64)
    if target_mode == "log1p":
        out = np.expm1(np.clip(p, -5.0, math.log1p(MAX_RATE)))
    elif target_mode == "rpm":
        dist = np.maximum(np.asarray(distance, dtype=np.float64), 1.0)
        out = p * dist
    else:
        raise ValueError(f"Unsupported target_mode: {target_mode!r}")
    return np.clip(out, MIN_RATE, MAX_RATE)


class CategoricalEncoder:
    """Deterministic categorical encoder reserving index 0 for <UNK>."""

    def __init__(self, cols: list[str] | tuple[str, ...] = CAT_COLS) -> None:
        self.cols = list(cols)
        self.vocabs_: dict[str, dict[str, int]] = {}
        self.cardinalities_: list[int] = []

    def fit(self, df: pd.DataFrame) -> CategoricalEncoder:
        self.vocabs_ = {}
        self.cardinalities_ = []
        for col in self.cols:
            unique_vals = sorted(df[col].astype(str).fillna("<MISSING>").unique().tolist())
            vocab = {val: idx + 1 for idx, val in enumerate(unique_vals)}
            self.vocabs_[col] = vocab
            self.cardinalities_.append(len(vocab) + 1)  # +1 for index 0 (<UNK>)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros((len(df), len(self.cols)), dtype=np.int64)
        for j, col in enumerate(self.cols):
            vocab = self.vocabs_[col]
            series = df[col].astype(str).fillna("<MISSING>")
            out[:, j] = series.map(vocab).fillna(0).astype(np.int64).to_numpy()
        return out

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


def group_feature_indices(feature_names: list[str]) -> list[list[int]]:
    """Group continuous feature columns into semantic tokens for FT-Transformer-lite."""
    groups: dict[str, list[int]] = {
        "distance_geo": [],
        "coords_deltas": [],
        "spatial_hub": [],
        "weight_equip": [],
        "calendar": [],
        "market": [],
        "te_rpm": [],
        "knn_rpm": [],
        "other": [],
    }
    for i, name in enumerate(feature_names):
        if name.startswith("market_") or name.startswith("quote_signal"):
            groups["market"].append(i)
        elif name.startswith("te_") or "unseen" in name:
            groups["te_rpm"].append(i)
        elif name.startswith("knn_"):
            groups["knn_rpm"].append(i)
        elif any(k in name for k in ("cluster", "hub", "centroid")):
            groups["spatial_hub"].append(i)
        elif any(
            k in name
            for k in (
                "dow",
                "doy",
                "day_",
                "week",
                "month",
                "weekend",
                "holiday",
                "is_nov",
                "is_dec",
            )
        ):
            groups["calendar"].append(i)
        elif any(k in name for k in ("weight", "equip_")):
            groups["weight_equip"].append(i)
        elif any(
            k in name for k in ("distance", "haversine", "detour")
        ):
            groups["distance_geo"].append(i)
        elif any(
            k in name for k in ("_lat", "_lon", "dlat", "dlon", "bearing", "mid_")
        ):
            groups["coords_deltas"].append(i)
        else:
            groups["other"].append(i)

    return [idxs for idxs in groups.values() if idxs]


def _emb_dim(cardinality: int, max_dim: int = 16) -> int:
    return min(max_dim, max(4, round(1.6 * (cardinality**0.56))))


class PeriodicEmbeddings(nn.Module):
    """PLR-style learnable sinusoidal embeddings for continuous features."""

    def __init__(self, n_features: int, n_freqs: int = 8, sigma: float = 0.1) -> None:
        super().__init__()
        self.coefficients = nn.Parameter(torch.randn(n_features, n_freqs) * sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F) -> angles: (B, F, K)
        angles = 2.0 * math.pi * x.unsqueeze(-1) * self.coefficients.unsqueeze(0)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1).flatten(1)


class ResNetBlock(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class TabularResNet(nn.Module):
    """Tabular ResNet with entity embeddings (<UNK>-safe) and PLR periodic numeric embeddings."""

    def __init__(
        self,
        n_num: int,
        cat_cardinalities: list[int],
        d_hidden: int = 256,
        n_blocks: int = 3,
        n_freqs: int = 6,
        dropout: float = 0.2,
        cat_dropout: float = 0.05,
        plr_sigma: float = 0.1,
    ) -> None:
        super().__init__()
        self.cat_dropout = cat_dropout
        self.embeddings = nn.ModuleList(
            [nn.Embedding(card, _emb_dim(card)) for card in cat_cardinalities]
        )
        cat_out = sum(e.embedding_dim for e in self.embeddings)

        self.plr = PeriodicEmbeddings(n_num, n_freqs=n_freqs, sigma=plr_sigma)
        plr_out = n_num * 2 * n_freqs
        self.num_proj = nn.Sequential(
            nn.Linear(plr_out + n_num, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
        )
        self.input_proj = nn.Linear(d_hidden + cat_out, d_hidden)
        self.blocks = nn.ModuleList(
            [ResNetBlock(d_hidden, dropout=dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        if self.training and self.cat_dropout > 0.0:
            # Drop a small fraction of pickup/delivery indices (cols 0, 1) to <UNK> (0)
            # so the model explicitly learns to generalize from spatial features on unseen cities.
            drop_mask = torch.rand_like(x_cat[:, :2], dtype=torch.float32) < self.cat_dropout
            x_cat = x_cat.clone()
            x_cat[:, :2] = x_cat[:, :2].masked_fill(drop_mask, 0)

        emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        x_cat_emb = torch.cat(emb_list, dim=-1)

        x_plr = self.plr(x_num)
        x_num_h = self.num_proj(torch.cat([x_num, x_plr], dim=-1))

        h = self.input_proj(torch.cat([x_num_h, x_cat_emb], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h).squeeze(-1)


class GatedTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention block with SwiGLU-style gated FFN."""

    def __init__(
        self, d_token: int, n_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.attn = nn.MultiheadAttention(
            d_token, n_heads, dropout=dropout, batch_first=True
        )
        self.drop1 = nn.Dropout(dropout)

        d_ff = d_token * ffn_mult
        self.norm2 = nn.LayerNorm(d_token)
        self.ff_gate = nn.Linear(d_token, d_ff * 2)
        self.ff_out = nn.Linear(d_ff, d_token)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop1(attn_out)

        h2 = self.norm2(x)
        val, gate = self.ff_gate(h2).chunk(2, dim=-1)
        gated = val * nn.functional.silu(gate)
        x = x + self.drop2(self.ff_out(gated))
        return x


class FTTransformerLite(nn.Module):
    """Lightweight Gated-Attention / FT-Transformer over semantic feature-group tokens."""

    def __init__(
        self,
        feature_groups: list[list[int]],
        cat_cardinalities: list[int],
        d_token: int = 64,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.15,
        cat_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.feature_groups = feature_groups
        self.cat_dropout = cat_dropout

        # Register index tensors as buffers so device transfer is automatic
        for gi, idxs in enumerate(feature_groups):
            self.register_buffer(f"group_idx_{gi}", torch.tensor(idxs, dtype=torch.long))

        self.num_tokenizers = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(len(idxs), d_token * 2),
                    nn.SiLU(),
                    nn.Linear(d_token * 2, d_token),
                    nn.LayerNorm(d_token),
                )
                for idxs in feature_groups
            ]
        )
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(card, d_token) for card in cat_cardinalities]
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_token))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        n_tokens = 1 + len(feature_groups) + len(cat_cardinalities)
        self.token_bias = nn.Parameter(torch.zeros(1, n_tokens, d_token))
        nn.init.trunc_normal_(self.token_bias, std=0.02)

        self.blocks = nn.ModuleList(
            [
                GatedTransformerBlock(d_token, n_heads=n_heads, ffn_mult=2, dropout=dropout)
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_token * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_token * 2, 1),
        )

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        bsz = x_num.size(0)
        if self.training and self.cat_dropout > 0.0:
            drop_mask = torch.rand_like(x_cat[:, :2], dtype=torch.float32) < self.cat_dropout
            x_cat = x_cat.clone()
            x_cat[:, :2] = x_cat[:, :2].masked_fill(drop_mask, 0)

        tokens: list[torch.Tensor] = [self.cls_token.expand(bsz, -1, -1)]
        for gi, tok in enumerate(self.num_tokenizers):
            idxs = getattr(self, f"group_idx_{gi}")
            xg = x_num.index_select(1, idxs)
            tokens.append(tok(xg).unsqueeze(1))
        for ci, emb in enumerate(self.cat_embeddings):
            tokens.append(emb(x_cat[:, ci]).unsqueeze(1))

        x = torch.cat(tokens, dim=1) + self.token_bias
        for blk in self.blocks:
            x = blk(x)

        cls_out = x[:, 0, :]
        mean_out = x[:, 1:, :].mean(dim=1)
        return self.head(torch.cat([cls_out, mean_out], dim=-1)).squeeze(-1)


@dataclass
class DLConfig:
    arch: str = "resnet"  # "resnet" | "ft_transformer"
    feature_mode: str = "full"  # "full" | "reduced"
    target_mode: str = "log1p"  # "log1p" | "rpm"
    loss_name: str = "huber"  # "huber" | "mse"
    huber_delta: float = 0.25
    batch_size: int = 512
    epochs: int = 35
    patience: int = 7
    lr: float = 1.5e-3
    weight_decay: float = 1e-4
    es_frac: float = 0.12
    cat_dropout: float = 0.05
    d_hidden: int = 256
    n_blocks: int = 3
    n_freqs: int = 6
    d_token: int = 64
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.2
    clip_val: float = 8.0
    grad_clip: float = 1.0
    use_quote_signal: bool = False


def _make_loss(loss_name: str, huber_delta: float) -> nn.Module:
    if loss_name == "huber":
        return nn.HuberLoss(delta=huber_delta)
    if loss_name == "mse":
        return nn.MSELoss()
    raise ValueError(f"Unsupported loss_name: {loss_name!r}")


def _build_model(
    cfg: DLConfig,
    feature_names: list[str],
    cat_cardinalities: list[int],
) -> nn.Module:
    if cfg.arch == "resnet":
        return TabularResNet(
            n_num=len(feature_names),
            cat_cardinalities=cat_cardinalities,
            d_hidden=cfg.d_hidden,
            n_blocks=cfg.n_blocks,
            n_freqs=cfg.n_freqs,
            dropout=cfg.dropout,
            cat_dropout=cfg.cat_dropout,
        )
    if cfg.arch == "ft_transformer":
        groups = group_feature_indices(feature_names)
        return FTTransformerLite(
            feature_groups=groups,
            cat_cardinalities=cat_cardinalities,
            d_token=cfg.d_token,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            dropout=cfg.dropout,
            cat_dropout=cfg.cat_dropout,
        )
    raise ValueError(f"Unsupported arch: {cfg.arch!r}")


def _temporal_es_split(df: pd.DataFrame, es_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Chronologically split training frame into (fit_pos, es_pos) for leak-free early stopping."""
    order = np.argsort(pd.to_datetime(df[DATE_COL]).to_numpy(), kind="mergesort")
    n_es = max(32, int(round(len(order) * es_frac)))
    n_es = min(n_es, max(1, len(order) // 4))
    return order[:-n_es], order[-n_es:]


def fit_predict_prepared(
    *,
    X_fit: np.ndarray,
    c_fit: np.ndarray,
    y_fit_t: np.ndarray,
    X_es: np.ndarray,
    c_es: np.ndarray,
    y_es_raw: np.ndarray,
    dist_es: np.ndarray,
    eval_sets: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    feature_names: list[str],
    cat_cardinalities: list[int],
    cfg: DLConfig,
    seed: int = SEED,
    device: torch.device | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Train a single PyTorch model on prepared arrays and predict on eval_sets."""
    set_seed(seed)
    dev = device or get_device()

    model = _build_model(cfg, feature_names, cat_cardinalities).to(dev)
    criterion = _make_loss(cfg.loss_name, cfg.huber_delta)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs), eta_min=cfg.lr * 0.02
    )

    x_fit_t = torch.from_numpy(X_fit.astype(np.float32))
    c_fit_t = torch.from_numpy(c_fit.astype(np.int64))
    y_fit_tensor = torch.from_numpy(y_fit_t.astype(np.float32))
    loader = DataLoader(
        TensorDataset(x_fit_t, c_fit_t, y_fit_tensor),
        batch_size=cfg.batch_size,
        shuffle=True,
        drop_last=False,
    )

    x_es_t = torch.from_numpy(X_es.astype(np.float32)).to(dev)
    c_es_t = torch.from_numpy(c_es.astype(np.int64)).to(dev)

    best_rmse = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        for xb, cb, yb in loader:
            xb = xb.to(dev, non_blocking=True)
            cb = cb.to(dev, non_blocking=True)
            yb = yb.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb, cb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            es_preds_t = model(x_es_t, c_es_t).cpu().numpy()
        es_preds = decode_target(es_preds_t, dist_es, cfg.target_mode)
        es_rmse = float(np.sqrt(np.mean((y_es_raw - es_preds) ** 2)))

        if es_rmse < best_rmse - 1e-4:
            best_rmse = es_rmse
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                break

    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})

    model.eval()
    eval_preds: list[np.ndarray] = []
    with torch.no_grad():
        for X_ev, c_ev, dist_ev in eval_sets:
            preds_chunks: list[np.ndarray] = []
            for start in range(0, len(X_ev), max(cfg.batch_size, 1024)):
                end = start + max(cfg.batch_size, 1024)
                xb = torch.from_numpy(X_ev[start:end].astype(np.float32)).to(dev)
                cb = torch.from_numpy(c_ev[start:end].astype(np.int64)).to(dev)
                preds_chunks.append(model(xb, cb).cpu().numpy())
            raw_out = (
                np.concatenate(preds_chunks)
                if preds_chunks
                else np.empty(0, dtype=np.float32)
            )
            eval_preds.append(decode_target(raw_out, dist_ev, cfg.target_mode))

    info = {
        "best_epoch": best_epoch,
        "es_rmse": best_rmse,
        "device": str(dev),
        "n_params": int(sum(p.numel() for p in model.parameters())),
    }
    del model, optimizer, scheduler, x_es_t, c_es_t, best_state
    return eval_preds, info


def prepare_fold_arrays(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    eval_dfs: list[pd.DataFrame],
    cfg: DLConfig,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit FeaturePipeline, CategoricalEncoder, and RobustScaler strictly on train_fit."""
    fit_pos, es_pos = _temporal_es_split(train_df, cfg.es_frac)
    df_fit = train_df.iloc[fit_pos]
    y_fit = y_train[fit_pos]
    df_es = train_df.iloc[es_pos]
    y_es = y_train[es_pos]

    pipe = FeaturePipeline(
        mode=cfg.feature_mode,
        use_market_index=(cfg.feature_mode == "full"),
        use_quote_signal=cfg.use_quote_signal if cfg.feature_mode == "full" else False,
        seed=seed,
    )
    X_fit_df = pipe.fit_transform(df_fit, y_fit, use_oof_te=True)
    X_es_df = pipe.transform(df_es)
    X_eval_dfs = [pipe.transform(df_ev) for df_ev in eval_dfs]

    scaler = RobustScaler()
    X_fit = np.clip(
        scaler.fit_transform(X_fit_df.to_numpy(dtype=np.float64)), -cfg.clip_val, cfg.clip_val
    )
    X_es = np.clip(
        scaler.transform(X_es_df.to_numpy(dtype=np.float64)), -cfg.clip_val, cfg.clip_val
    )
    X_evals = [
        np.clip(scaler.transform(df.to_numpy(dtype=np.float64)), -cfg.clip_val, cfg.clip_val)
        for df in X_eval_dfs
    ]

    cat_enc = CategoricalEncoder(CAT_COLS)
    c_fit = cat_enc.fit_transform(df_fit)
    c_es = cat_enc.transform(df_es)
    c_evals = [cat_enc.transform(df_ev) for df_ev in eval_dfs]

    dist_fit = df_fit["distance"].to_numpy(dtype=np.float64)
    dist_es = df_es["distance"].to_numpy(dtype=np.float64)
    dist_evals = [df_ev["distance"].to_numpy(dtype=np.float64) for df_ev in eval_dfs]

    return {
        "X_fit": X_fit,
        "c_fit": c_fit,
        "y_fit_t": encode_target(y_fit, dist_fit, cfg.target_mode),
        "X_es": X_es,
        "c_es": c_es,
        "y_es_raw": y_es,
        "dist_es": dist_es,
        "eval_sets": list(zip(X_evals, c_evals, dist_evals, strict=True)),
        "feature_names": pipe.get_feature_names_out(),
        "cat_cardinalities": cat_enc.cardinalities_,
    }


def train_multiseed_fold(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    eval_dfs: list[pd.DataFrame],
    cfg: DLConfig,
    seeds: tuple[int, ...] = DL_SEEDS,
    device: torch.device | None = None,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    """Fit FeaturePipeline once per fold (on train_fit) and average predictions over seeds."""
    prepared = prepare_fold_arrays(train_df, y_train, eval_dfs, cfg, seed=seeds[0])
    seed_preds_list: list[list[np.ndarray]] = [[] for _ in eval_dfs]
    infos: list[dict[str, Any]] = []

    for seed in seeds:
        preds, info = fit_predict_prepared(
            X_fit=prepared["X_fit"],
            c_fit=prepared["c_fit"],
            y_fit_t=prepared["y_fit_t"],
            X_es=prepared["X_es"],
            c_es=prepared["c_es"],
            y_es_raw=prepared["y_es_raw"],
            dist_es=prepared["dist_es"],
            eval_sets=prepared["eval_sets"],
            feature_names=prepared["feature_names"],
            cat_cardinalities=prepared["cat_cardinalities"],
            cfg=cfg,
            seed=seed,
            device=device,
        )
        for i, p in enumerate(preds):
            seed_preds_list[i].append(p)
        infos.append({"seed": seed, **info})

    mean_preds = [np.mean(np.stack(plist, axis=0), axis=0) for plist in seed_preds_list]
    clear_cuda_cache()
    return mean_preds, infos


def run_ablation(
    train: pd.DataFrame,
    holdout_fold: Any,
    device: torch.device,
) -> tuple[list[dict[str, Any]], str, str]:
    """Compare target (log1p vs rpm) x loss (huber vs mse) on 2-month holdout."""
    y_all = train[TARGET_COL].to_numpy(dtype=np.float64)
    holdout_train = train.iloc[holdout_fold.train_idx]
    holdout_val = train.iloc[holdout_fold.val_idx]
    y_hval = y_all[holdout_fold.val_idx]

    combos = [
        ("log1p", "huber"),
        ("log1p", "mse"),
        ("rpm", "huber"),
        ("rpm", "mse"),
    ]
    results: list[dict[str, Any]] = []
    base_cfg = DLConfig(arch="resnet", feature_mode="full", epochs=30, patience=6)
    # Prepare features once for fair identical-input ablation
    prepared = prepare_fold_arrays(
        holdout_train, y_all[holdout_fold.train_idx], [holdout_val], base_cfg, seed=SEED
    )
    dist_hfit = holdout_train.iloc[_temporal_es_split(holdout_train, base_cfg.es_frac)[0]][
        "distance"
    ].to_numpy(dtype=np.float64)
    y_hfit_raw = y_all[holdout_fold.train_idx][
        _temporal_es_split(holdout_train, base_cfg.es_frac)[0]
    ]

    for target_mode, loss_name in combos:
        cfg = DLConfig(
            arch="resnet",
            feature_mode="full",
            target_mode=target_mode,
            loss_name=loss_name,
            huber_delta=0.25 if target_mode == "log1p" else 0.35,
            epochs=30,
            patience=6,
        )
        y_fit_t = encode_target(y_hfit_raw, dist_hfit, target_mode)
        preds, info = fit_predict_prepared(
            X_fit=prepared["X_fit"],
            c_fit=prepared["c_fit"],
            y_fit_t=y_fit_t,
            X_es=prepared["X_es"],
            c_es=prepared["c_es"],
            y_es_raw=prepared["y_es_raw"],
            dist_es=prepared["dist_es"],
            eval_sets=prepared["eval_sets"],
            feature_names=prepared["feature_names"],
            cat_cardinalities=prepared["cat_cardinalities"],
            cfg=cfg,
            seed=SEED,
            device=device,
        )
        m = regression_metrics(y_hval, preds[0])
        run_name = f"dl_ablation_resnet_{target_mode}_{loss_name}"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.log_params(
                {
                    "model_family": "dl_ablation",
                    "arch": "resnet",
                    "feature_mode": "full",
                    "target": target_mode,
                    "loss": loss_name,
                    "seed": SEED,
                    "device": info["device"],
                }
            )
            mlflow.log_metrics(
                {
                    "holdout_rmse": m["rmse"],
                    "holdout_mae": m["mae"],
                    "holdout_mape": m["mape"],
                    "holdout_r2": m["r2"],
                    "best_epoch": info["best_epoch"],
                }
            )
            run_id = run.info.run_id
        results.append(
            {
                "run_name": run_name,
                "target_mode": target_mode,
                "loss_name": loss_name,
                "mlflow_run_id": run_id,
                **m,
                "best_epoch": info["best_epoch"],
            }
        )
        print(
            f"[ablation] {target_mode:5s} + {loss_name:5s} | "
            f"holdout RMSE={m['rmse']:.2f} MAE={m['mae']:.2f} R2={m['r2']:.4f} "
            f"(ep={info['best_epoch']})"
        )
        clear_cuda_cache()

    best = min(results, key=lambda r: r["rmse"])
    return results, best["target_mode"], best["loss_name"]


def run_smoke_test(train: pd.DataFrame, device: torch.device) -> dict[str, Any]:
    """Quick 2-epoch CUDA smoke test on a small slice before full multi-fold training."""
    sub = train.iloc[:2048].copy()
    y_sub = sub[TARGET_COL].to_numpy(dtype=np.float64)
    out: dict[str, Any] = {}
    for arch in ("resnet", "ft_transformer"):
        cfg = DLConfig(arch=arch, feature_mode="full", epochs=2, patience=2, batch_size=256)
        preds, infos = train_multiseed_fold(
            sub.iloc[:1500],
            y_sub[:1500],
            [sub.iloc[1500:]],
            cfg,
            seeds=(SEED,),
            device=device,
        )
        assert np.all(np.isfinite(preds[0])) and np.all(preds[0] > 0)
        out[arch] = infos[0]
        print(f"[smoke] {arch:14s} OK on {infos[0]['device']} (params={infos[0]['n_params']})")
    return out


def run_all_dl(
    *,
    smoke_only: bool = False,
    epochs: int = 35,
    patience: int = 7,
    seeds: tuple[int, ...] = DL_SEEDS,
) -> dict[str, Any]:
    """Train and log DL ablations + full multi-seed CV/holdout/val/dec models."""
    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLRUNS_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    device = get_device(prefer_cuda=True)
    print(f"Using device: {device}")
    train, val, dec = load_raw_data()
    y_all = train[TARGET_COL].to_numpy(dtype=np.float64)

    smoke_info = run_smoke_test(train, device)
    if smoke_only:
        return {"smoke": smoke_info}

    cv_folds = make_expanding_cv_splits(train)
    holdout_fold = make_holdout_split(train)
    assert_no_temporal_leakage(train, [*cv_folds, holdout_fold])

    ablation_results, best_target, best_loss = run_ablation(train, holdout_fold, device)
    print(f"Best target/loss from ablation: target={best_target}, loss={best_loss}")
    huber_delta = 0.25 if best_target == "log1p" else 0.35

    # Run reduced model first so its December predictions are available to save in full bundles too.
    model_specs: list[dict[str, Any]] = [
        {
            "name": "dl_resnet_reduced",
            "cfg": DLConfig(
                arch="resnet",
                feature_mode="reduced",
                target_mode=best_target,
                loss_name=best_loss,
                huber_delta=huber_delta,
                epochs=epochs,
                patience=patience,
                d_hidden=256,
                n_blocks=3,
                n_freqs=6,
                dropout=0.2,
                lr=1.5e-3,
            ),
            "dec_safe": True,
        },
        {
            "name": "dl_resnet_full",
            "cfg": DLConfig(
                arch="resnet",
                feature_mode="full",
                target_mode=best_target,
                loss_name=best_loss,
                huber_delta=huber_delta,
                epochs=epochs,
                patience=patience,
                d_hidden=256,
                n_blocks=3,
                n_freqs=6,
                dropout=0.2,
                lr=1.5e-3,
            ),
            "dec_safe": False,
        },
        {
            "name": "dl_ft_transformer_full",
            "cfg": DLConfig(
                arch="ft_transformer",
                feature_mode="full",
                target_mode=best_target,
                loss_name=best_loss,
                huber_delta=huber_delta,
                epochs=epochs,
                patience=patience,
                d_token=64,
                n_layers=2,
                n_heads=4,
                dropout=0.15,
                lr=1.2e-3,
                batch_size=512,
            ),
            "dec_safe": False,
        },
    ]

    summary_models: list[dict[str, Any]] = []
    reduced_dec_pred: np.ndarray | None = None

    for spec in model_specs:
        name = spec["name"]
        cfg: DLConfig = spec["cfg"]
        print(f"\n=== Training {name} ({cfg.arch}, mode={cfg.feature_mode}, seeds={seeds}) ===")

        # 1. Expanding-window temporal CV (2025-06..2025-10)
        cv_idx_parts: list[np.ndarray] = []
        cv_pred_parts: list[np.ndarray] = []
        fold_metrics: list[dict[str, Any]] = []
        for fold in cv_folds:
            (pred,), _ = train_multiseed_fold(
                train.iloc[fold.train_idx],
                y_all[fold.train_idx],
                [train.iloc[fold.val_idx]],
                cfg,
                seeds=seeds,
                device=device,
            )
            m = regression_metrics(y_all[fold.val_idx], pred)
            fold_metrics.append({"fold": fold.name, **m})
            cv_idx_parts.append(fold.val_idx)
            cv_pred_parts.append(pred)
            print(f"  [CV {fold.name}] RMSE={m['rmse']:.2f} MAE={m['mae']:.2f} R2={m['r2']:.4f}")

        cv_idx = np.concatenate(cv_idx_parts)
        cv_pred = np.concatenate(cv_pred_parts)
        order = np.argsort(cv_idx)
        cv_idx = cv_idx[order]
        cv_pred = cv_pred[order]

        cv_mean_rmse = float(np.mean([f["rmse"] for f in fold_metrics]))
        cv_std_rmse = float(np.std([f["rmse"] for f in fold_metrics]))
        cv_mean_mae = float(np.mean([f["mae"] for f in fold_metrics]))
        cv_mean_mape = float(np.mean([f["mape"] for f in fold_metrics]))
        cv_mean_r2 = float(np.mean([f["r2"] for f in fold_metrics]))

        # 2. Primary 2-month holdout (2025-09..2025-10)
        holdout_train = train.iloc[holdout_fold.train_idx]
        holdout_val = train.iloc[holdout_fold.val_idx]
        (holdout_pred,), _ = train_multiseed_fold(
            holdout_train,
            y_all[holdout_fold.train_idx],
            [holdout_val],
            cfg,
            seeds=seeds,
            device=device,
        )
        hm = regression_metrics(y_all[holdout_fold.val_idx], holdout_pred)
        holdout_slices = slice_diagnostics(
            holdout_val, y_all[holdout_fold.val_idx], holdout_pred, train_df=holdout_train
        )
        print(
            f"  [Holdout] RMSE={hm['rmse']:.2f} MAE={hm['mae']:.2f} "
            f"MAPE={hm['mape']:.2f}% R2={hm['r2']:.4f}"
        )

        # 3. Full-train refit for validation.csv (+ december-chart-inputs.csv for reduced)
        if spec["dec_safe"]:
            (val_pred, dec_pred), full_infos = train_multiseed_fold(
                train, y_all, [val, dec], cfg, seeds=seeds, device=device
            )
            reduced_dec_pred = dec_pred
        else:
            (val_pred,), full_infos = train_multiseed_fold(
                train, y_all, [val], cfg, seeds=seeds, device=device
            )
            assert reduced_dec_pred is not None
            dec_pred = reduced_dec_pred

        with mlflow.start_run(run_name=name) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "model_family": "dl",
                    "arch": cfg.arch,
                    "feature_mode": cfg.feature_mode,
                    "target": cfg.target_mode,
                    "loss": cfg.loss_name,
                    "seeds": ",".join(str(s) for s in seeds),
                    "epochs": cfg.epochs,
                    "batch_size": cfg.batch_size,
                    "lr": cfg.lr,
                    "n_params": full_infos[0]["n_params"],
                    "device": full_infos[0]["device"],
                    "dec_safe": spec["dec_safe"],
                }
            )
            mlflow.log_metrics(
                {
                    "holdout_rmse": hm["rmse"],
                    "holdout_mae": hm["mae"],
                    "holdout_mape": hm["mape"],
                    "holdout_r2": hm["r2"],
                    "cv_mean_rmse": cv_mean_rmse,
                    "cv_std_rmse": cv_std_rmse,
                    "cv_mean_mae": cv_mean_mae,
                    "cv_mean_mape": cv_mean_mape,
                    "cv_mean_r2": cv_mean_r2,
                }
            )

        bundle_path = PREDS_DIR / f"{name}.npz"
        save_prediction_bundle(
            bundle_path,
            cv_idx=cv_idx,
            cv_pred=cv_pred,
            holdout_idx=holdout_fold.val_idx,
            holdout_pred=holdout_pred,
            val_load_id=val["load_id"].to_numpy(),
            val_pred=val_pred,
            dec_date=dec["date"].dt.strftime("%Y-%m-%d").to_numpy(),
            dec_pred=dec_pred,
            model_name=name,
            feature_mode=cfg.feature_mode,
            mlflow_run_id=run_id,
        )

        summary_models.append(
            {
                "name": name,
                "arch": cfg.arch,
                "feature_mode": cfg.feature_mode,
                "target_mode": cfg.target_mode,
                "loss_name": cfg.loss_name,
                "dec_safe": spec["dec_safe"],
                "mlflow_run_id": run_id,
                "n_params": full_infos[0]["n_params"],
                "bundle_path": str(bundle_path.relative_to(ROOT_DIR)),
                "holdout": hm,
                "cv_mean": {
                    "rmse": cv_mean_rmse,
                    "std_rmse": cv_std_rmse,
                    "mae": cv_mean_mae,
                    "mape": cv_mean_mape,
                    "r2": cv_mean_r2,
                },
                "cv_folds": fold_metrics,
                "holdout_slices": holdout_slices.to_dict(orient="records"),
                "val_pred_stats": {
                    "min": float(np.min(val_pred)),
                    "median": float(np.median(val_pred)),
                    "max": float(np.max(val_pred)),
                    "mean": float(np.mean(val_pred)),
                },
                "dec_pred_stats": {
                    "min": float(np.min(dec_pred)),
                    "median": float(np.median(dec_pred)),
                    "max": float(np.max(dec_pred)),
                    "mean": float(np.mean(dec_pred)),
                },
            }
        )

    summary = {
        "device": str(device),
        "seeds": list(seeds),
        "smoke": smoke_info,
        "best_target_mode": best_target,
        "best_loss_name": best_loss,
        "ablation": ablation_results,
        "models": summary_models,
    }
    summary_path = PREDS_DIR / "dl_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved DL summary to {summary_path}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PyTorch CUDA deep learning models.")
    parser.add_argument("--smoke-only", action="store_true", help="Run only 2-epoch smoke test.")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=7)
    args = parser.parse_args()
    run_all_dl(smoke_only=args.smoke_only, epochs=args.epochs, patience=args.patience)


if __name__ == "__main__":
    main()
