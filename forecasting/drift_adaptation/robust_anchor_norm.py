"""Route 3: Robust local median/IQR normalization + causal predispatch spread anchoring.

Replaces static global Z-score target/price scaling and non-robust mean/std RevIN with:
1. Per-window causal 72h median & clipped normalized IQR (1.349 * sigma ~= IQR);
2. Causal predispatch RRP spread anchoring (anchor = (1 - gamma_pd)*med + gamma_pd*clip(pd));
3. Smooth linear-to-asinh tail compression for extreme exogenous & lookback spikes;
4. Optional inverse-variance / volatility weighting ((sigma / mean_sigma_train)**beta_sigma).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS, invert_target_values
from forecasting.aligned_scoring import QUANTILE_LEVELS
from .online_calibrator import assert_no_test_split_path


def asinh_tail_compress(values: np.ndarray, threshold: float) -> np.ndarray:
    """Identity inside [-threshold, threshold]; smooth log/asinh damping outside."""
    tau = float(threshold)
    if not np.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"threshold must be positive finite, got {threshold}")
    arr = np.asarray(values, dtype=np.float64)
    abs_v = np.abs(arr)
    excess = np.maximum(0.0, abs_v - tau)
    compressed = np.where(abs_v <= tau, arr, np.sign(arr) * (tau + np.arcsinh(excess)))
    return compressed.astype(np.asarray(values).dtype if np.asarray(values).dtype in (np.float32, np.float64) else np.float64)


def extract_raw_predispatch_rrp(split: Any) -> tuple[int | None, np.ndarray | None]:
    """Recover raw AUD/MWh predispatch_rrp [N, H] from an AlignedSplit without leakage."""
    first_ds = getattr(split, "dataset", None)
    if first_ds is not None and "predispatch_rrp" in getattr(first_ds, "future_exogenous_feature_names", ()):
        pd_idx = list(first_ds.future_exogenous_feature_names).index("predispatch_rrp")
        stdzr = getattr(first_ds, "future_exogenous_full_standardizer", None)
        if stdzr is None:
            stdzr = getattr(first_ds, "future_exogenous_standardizer", None)
        if stdzr is not None:
            if pd_idx >= len(stdzr.mean) or pd_idx >= len(stdzr.std):
                raise ValueError(
                    f"future_exogenous standardizer length ({len(stdzr.mean)}) does not cover predispatch_rrp idx={pd_idx}"
                )
            raw_pd_std = (
                np.asarray(split.inputs["future_exogenous"][..., pd_idx], dtype=np.float64) * float(stdzr.std[pd_idx])
                + float(stdzr.mean[pd_idx])
            )
            if split.metadata.get("price_transform", "identity") == "asinh":
                loc = float(split.metadata.get("price_transform_location", 0.0))
                scale = float(split.metadata.get("price_transform_scale", 1.0))
                return pd_idx, np.sinh(raw_pd_std) * scale + loc
            return pd_idx, raw_pd_std

    meta = getattr(split, "metadata", {}) or {}
    if all(k in meta for k in ("predispatch_rrp_index", "predispatch_rrp_mean", "predispatch_rrp_std")):
        pd_idx = int(meta["predispatch_rrp_index"])
        pd_mean = float(meta["predispatch_rrp_mean"])
        pd_std = float(meta["predispatch_rrp_std"])
        fex = np.asarray(split.inputs["future_exogenous"], dtype=np.float64)
        if 0 <= pd_idx < fex.shape[-1]:
            return pd_idx, fex[..., pd_idx] * pd_std + pd_mean

    return None, None


@dataclass
class LocalAnchorStats:
    """Per-sample causal local anchor, robust scale, and sample weight."""

    median: np.ndarray        # (N, 1) float64
    sigma: np.ndarray         # (N, 1) float64
    anchor: np.ndarray        # (N, H) float64
    sample_weight: np.ndarray # (N,) float32


class RobustAnchorTransform:
    """Training-fitted scale clipper & invertible per-window local normalization."""

    def __init__(
        self,
        *,
        gamma_pd: float = 0.35,
        tau_price: float = 6.0,
        tau_exog: float | None = 4.5,
        c_pd: float = 8.0,
        sigma_floor: float = 10.0,
        beta_sigma: float = 0.0,
    ) -> None:
        if not (0.0 <= float(gamma_pd) <= 1.0):
            raise ValueError("gamma_pd must be in [0, 1]")
        if float(tau_price) <= 0.0:
            raise ValueError("tau_price must be positive")
        if tau_exog is not None and float(tau_exog) <= 0.0:
            raise ValueError("tau_exog must be positive when provided")
        if float(c_pd) <= 0.0 or float(sigma_floor) <= 0.0:
            raise ValueError("c_pd and sigma_floor must be positive")
        if not (0.0 <= float(beta_sigma) <= 1.0):
            raise ValueError("beta_sigma must be in [0, 1]")

        self.gamma_pd = float(gamma_pd)
        self.tau_price = float(tau_price)
        self.tau_exog = None if tau_exog is None else float(tau_exog)
        self.c_pd = float(c_pd)
        self.sigma_floor = float(sigma_floor)
        self.beta_sigma = float(beta_sigma)

        self.sigma_min_: float | None = None
        self.sigma_max_: float | None = None
        self.mean_sigma_train_: float | None = None
        self.continuous_future_cols_: tuple[int, ...] = ()
        self.pd_idx_: int | None = None

    def fit(self, train_split: Any) -> "RobustAnchorTransform":
        if train_split.metadata.get("split") == "test":
            raise RuntimeError("Refusing to fit RobustAnchorTransform on held-out test split")

        raw_hist = invert_target_values(
            train_split.inputs["history_values"][..., 0],
            train_split.metadata,
            dtype=np.float64,
        )
        iqr_tr = (np.percentile(raw_hist, 75, axis=1) - np.percentile(raw_hist, 25, axis=1)) / 1.349
        self.sigma_min_ = max(self.sigma_floor, float(np.percentile(iqr_tr, 10)))
        self.sigma_max_ = max(self.sigma_min_ + 1.0, float(np.percentile(iqr_tr, 99)))
        sigma_tr = np.clip(iqr_tr, self.sigma_min_, self.sigma_max_)
        self.mean_sigma_train_ = float(np.mean(sigma_tr))

        pd_idx, _ = extract_raw_predispatch_rrp(train_split)
        self.pd_idx_ = pd_idx
        fex = np.asarray(train_split.inputs["future_exogenous"], dtype=np.float32)
        cont_cols: list[int] = []
        for col_idx in range(fex.shape[-1]):
            if col_idx == pd_idx:
                continue
            col = fex[..., col_idx]
            # Preserve binary availability indicators (e.g., predispatch_covered, ic_covered) untouched.
            if not np.all(np.isin(col, (0.0, 1.0))):
                cont_cols.append(col_idx)
        self.continuous_future_cols_ = tuple(cont_cols)
        return self

    def _require_fitted(self) -> None:
        if self.sigma_min_ is None or self.sigma_max_ is None or self.mean_sigma_train_ is None:
            raise RuntimeError("RobustAnchorTransform must be fitted on training split before transform_split")

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "gamma_pd": self.gamma_pd,
            "tau_price": self.tau_price,
            "tau_exog": self.tau_exog,
            "c_pd": self.c_pd,
            "sigma_floor": self.sigma_floor,
            "beta_sigma": self.beta_sigma,
            "sigma_min_": self.sigma_min_,
            "sigma_max_": self.sigma_max_,
            "mean_sigma_train_": self.mean_sigma_train_,
            "continuous_future_cols_": list(self.continuous_future_cols_),
            "pd_idx_": self.pd_idx_,
        }

    @classmethod
    def from_dict(cls, state: Mapping[str, Any]) -> "RobustAnchorTransform":
        obj = cls(
            gamma_pd=float(state["gamma_pd"]),
            tau_price=float(state["tau_price"]),
            tau_exog=None if state.get("tau_exog") is None else float(state["tau_exog"]),
            c_pd=float(state["c_pd"]),
            sigma_floor=float(state["sigma_floor"]),
            beta_sigma=float(state["beta_sigma"]),
        )
        obj.sigma_min_ = float(state["sigma_min_"])
        obj.sigma_max_ = float(state["sigma_max_"])
        obj.mean_sigma_train_ = float(state["mean_sigma_train_"])
        obj.continuous_future_cols_ = tuple(int(x) for x in state["continuous_future_cols_"])
        obj.pd_idx_ = None if state.get("pd_idx_") is None else int(state["pd_idx_"])
        return obj

    def transform_split(
        self,
        split: Any,
        *,
        include_targets: bool = True,
        allow_test: bool = False,
    ) -> tuple[AlignedSplit, LocalAnchorStats]:
        self._require_fitted()
        assert self.sigma_min_ is not None and self.sigma_max_ is not None and self.mean_sigma_train_ is not None

        if not allow_test and split.metadata.get("split") == "test":
            raise RuntimeError("Refusing to transform held-out test split during pre-2023 development")

        raw_hist = invert_target_values(
            split.inputs["history_values"][..., 0],
            split.metadata,
            dtype=np.float64,
        )
        pd_idx, raw_pd = extract_raw_predispatch_rrp(split)

        med = np.median(raw_hist, axis=1, keepdims=True)
        iqr = (np.percentile(raw_hist, 75, axis=1, keepdims=True) - np.percentile(raw_hist, 25, axis=1, keepdims=True)) / 1.349
        sigma = np.clip(iqr, self.sigma_min_, self.sigma_max_)

        n_samples, horizon = split.actual.shape
        if self.gamma_pd > 0.0 and raw_pd is not None:
            pd_clip = np.clip(raw_pd, med - self.c_pd * sigma, med + self.c_pd * sigma)
            anchor = (1.0 - self.gamma_pd) * med + self.gamma_pd * pd_clip
        else:
            anchor = np.broadcast_to(med, (n_samples, horizon)).copy()

        new_inputs = {k: np.asarray(split.inputs[k], dtype=np.float32).copy() for k in INPUT_KEYS}
        new_inputs["history_values"][..., 0] = asinh_tail_compress((raw_hist - med) / sigma, self.tau_price).astype(
            np.float32
        )

        if pd_idx is not None and raw_pd is not None and new_inputs["future_exogenous"].shape[-1] > pd_idx:
            new_inputs["future_exogenous"][..., pd_idx] = asinh_tail_compress(
                (raw_pd - med) / sigma, self.tau_price
            ).astype(np.float32)

        if self.tau_exog is not None:
            if new_inputs["history_values"].shape[-1] > 1:
                new_inputs["history_values"][..., 1:] = asinh_tail_compress(
                    new_inputs["history_values"][..., 1:], self.tau_exog
                ).astype(np.float32)
            for blk in ("origin_context", "ctf_exogenous"):
                if new_inputs[blk].shape[-1] > 0:
                    new_inputs[blk] = asinh_tail_compress(new_inputs[blk], self.tau_exog).astype(np.float32)
            for col_idx in self.continuous_future_cols_:
                if col_idx < new_inputs["future_exogenous"].shape[-1] and col_idx != pd_idx:
                    new_inputs["future_exogenous"][..., col_idx] = asinh_tail_compress(
                        new_inputs["future_exogenous"][..., col_idx], self.tau_exog
                    ).astype(np.float32)

        for key, vals in new_inputs.items():
            if not np.isfinite(vals).all():
                raise FloatingPointError(f"Non-finite values in transformed Route 3 block {key}")

        if include_targets:
            new_target = ((np.asarray(split.actual, dtype=np.float64) - anchor) / sigma).astype(np.float32)
        else:
            new_target = np.asarray(split.target, dtype=np.float32).copy()

        raw_w = (sigma[:, 0] / self.mean_sigma_train_) ** self.beta_sigma
        w_mean = float(np.mean(raw_w))
        sample_weight = (raw_w / w_mean if np.isfinite(w_mean) and w_mean > 0.0 else np.ones(n_samples)).astype(
            np.float32
        )

        new_meta = copy.deepcopy(dict(split.metadata))
        new_meta.update(
            {
                "target_mean": 0.0,
                "target_std": 1.0,
                "price_transform": "identity",
                "price_transform_location": 0.0,
                "price_transform_scale": 1.0,
                "standardization": "route3_robust_anchor",
                "route3_params": {
                    "gamma_pd": self.gamma_pd,
                    "tau_price": self.tau_price,
                    "tau_exog": self.tau_exog,
                    "c_pd": self.c_pd,
                    "sigma_floor": self.sigma_floor,
                    "beta_sigma": self.beta_sigma,
                    "sigma_min": float(self.sigma_min_),
                    "sigma_max": float(self.sigma_max_),
                },
            }
        )

        new_split = AlignedSplit(
            inputs=new_inputs,
            actual=np.asarray(split.actual, dtype=np.float64).copy(),
            origin_unix=np.asarray(split.origin_unix, dtype=np.int64).copy(),
            target_time_unix=np.asarray(split.target_time_unix, dtype=np.int64).copy(),
            metadata=new_meta,
            target=new_target,
            dataset=None,
        )
        stats = LocalAnchorStats(
            median=med.astype(np.float64),
            sigma=sigma.astype(np.float64),
            anchor=anchor.astype(np.float64),
            sample_weight=sample_weight,
        )
        return new_split, stats

    def invert_predictions(
        self,
        q_local: np.ndarray,
        stats: LocalAnchorStats,
        *,
        point_local: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        q_raw = stats.anchor[..., None] + stats.sigma[..., None] * np.asarray(q_local, dtype=np.float64)
        q_raw = np.sort(q_raw, axis=-1)
        if point_local is not None:
            p_raw = stats.anchor + stats.sigma * np.asarray(point_local, dtype=np.float64)
        else:
            p_raw = q_raw[..., 2].copy()
        return q_raw, p_raw


def _build_neural_model_and_loss(kind: str, config: Mapping[str, Any], example: dict[str, torch.Tensor]):
    from forecasting import general_baselines
    from forecasting.aligned_runner import NEURAL_MODELS, _native_batch
    from forecasting.gatets.model import build_gatets
    from forecasting.mlp.model import PlainMLP
    from forecasting.train import build_loss, build_model

    if kind not in NEURAL_MODELS:
        raise ValueError(f"Unsupported neural model kind: {kind}")

    if kind in ("full", "no_fields"):
        model_cfg = copy.deepcopy(dict(config))
        if kind == "no_fields":
            from forecasting.no_fields.model import configure

            model_cfg = configure(model_cfg)
        return build_model(model_cfg), build_loss(model_cfg)
    raw_kwargs = dict(config.get("model_baselines", {}).get(kind, {}))
    for train_key in ("learning_rate", "weight_decay", "lr_scheduler", "batch_size", "epochs", "patience"):
        raw_kwargs.pop(train_key, None)
    if kind == "mlp":
        return PlainMLP(example, example["future_calendar"].shape[1], **raw_kwargs), None
    if kind == "gatets_adapter":
        return build_gatets(kind, _native_batch(example), **raw_kwargs), None
    if kind == "timexer":
        from forecasting.timexer.model import build_timexer

        return build_timexer(example, **raw_kwargs), None
    return general_baselines.build(kind, _native_batch(example), **raw_kwargs), None


def _predict_local_split(
    model: nn.Module,
    kind: str,
    split: Any,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    from forecasting.aligned_runner import _forward

    model.eval()
    n = len(split)
    tensors = {k: torch.from_numpy(np.ascontiguousarray(split.inputs[k], dtype=np.float32)) for k in INPUT_KEYS}
    q_parts: list[np.ndarray] = []
    p_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = {k: v[start:end].to(device) for k, v in tensors.items()}
            q_out, full_out = _forward(model, kind, batch)
            q_parts.append(q_out.detach().cpu().numpy())
            if full_out is not None:
                p_parts.append(full_out["point_forecast"].squeeze(-1).detach().cpu().numpy())
    q_local = np.concatenate(q_parts, axis=0)
    p_local = np.concatenate(p_parts, axis=0) if p_parts else None
    return q_local, p_local


def fit_neural_route3(
    kind: str,
    train: Any,
    selection: Any,
    evaluation: Any,
    config: Mapping[str, Any],
    *,
    warmup_eval: Any | None = None,
    route3_params: Mapping[str, Any] | None = None,
    seed: int = 2026,
    epochs: int = 100,
    batch_size: int = 256,
    learning_rate: float = 3e-4,
    patience: int = 15,
    weight_decay: float = 1e-4,
    lr_scheduler: str | None = "cosine",
    device: str = "cpu",
    allow_test: bool = False,
    save_checkpoint_path: str | Path | None = None,
) -> dict[str, Any]:
    """Train a neural backbone with either GlobalZ (route3_params=None) or Route 3 local anchoring.

    Early stopping is always scored in raw AUD/MWh pinball loss on `selection.actual`.
    Returns raw-space quantile predictions for `evaluation` and optional `warmup_eval`.
    """
    from forecasting.aligned_runner import AlignedWindows, _forward
    from forecasting.train import set_seed

    for sp in (train, selection, evaluation):
        if not allow_test and sp.metadata.get("split") == "test":
            raise RuntimeError("Refusing to run fit_neural_route3 on held-out test split")
    if warmup_eval is not None and not allow_test and warmup_eval.metadata.get("split") == "test":
        raise RuntimeError("Refusing to run fit_neural_route3 warmup on held-out test split")

    if int(train.target_time_unix.max()) + 3600 > int(selection.origin_unix.min()):
        raise ValueError("train targets must strictly precede selection origins")
    if int(selection.target_time_unix.max()) + 3600 > int(evaluation.origin_unix.min()):
        raise ValueError("selection targets must strictly precede evaluation origins")

    set_seed(int(seed))
    dev = torch.device(device)

    if route3_params is None:
        tr_use, sel_use, ev_use, warm_use = train, selection, evaluation, warmup_eval
        transform = None
        tr_stats = sel_stats = ev_stats = warm_stats = None
        tr_weights = np.ones(len(tr_use), dtype=np.float32)
        beta_sigma = 0.0
    else:
        transform = RobustAnchorTransform(**route3_params).fit(train)
        tr_use, tr_stats = transform.transform_split(train, include_targets=True, allow_test=allow_test)
        sel_use, sel_stats = transform.transform_split(selection, include_targets=True, allow_test=allow_test)
        ev_use, ev_stats = transform.transform_split(evaluation, include_targets=False, allow_test=allow_test)
        if warmup_eval is not None:
            warm_use, warm_stats = transform.transform_split(warmup_eval, include_targets=False, allow_test=allow_test)
        else:
            warm_use, warm_stats = None, None
        tr_weights = tr_stats.sample_weight
        beta_sigma = float(transform.beta_sigma)

    cfg = copy.deepcopy(dict(config))
    cfg.setdefault("training", {})["epochs"] = int(epochs)

    first_row = AlignedWindows(tr_use)[0]
    example = {
        k: (v.unsqueeze(0) if isinstance(v, torch.Tensor) else torch.tensor(v).unsqueeze(0))
        for k, v in first_row.items()
    }
    model, criterion = _build_neural_model_and_loss(kind, cfg, example)
    model.to(dev)
    if criterion is not None:
        criterion.to(dev)

    optimizer = torch.optim.Adam(model.parameters(), lr=float(learning_rate), weight_decay=float(weight_decay))
    if lr_scheduler == "cosine":
        scheduler: Any = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))
    elif lr_scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=max(1, int(patience) // 3)
        )
    elif lr_scheduler in (None, "none"):
        scheduler = None
    else:
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler}")

    n_tr = len(tr_use)
    tr_inputs_t = {
        k: torch.from_numpy(np.ascontiguousarray(tr_use.inputs[k], dtype=np.float32)).to(dev) for k in INPUT_KEYS
    }
    target_t = torch.from_numpy(np.ascontiguousarray(tr_use.target[..., None], dtype=np.float32)).to(dev)
    actual_t = torch.from_numpy(np.ascontiguousarray(tr_use.actual[..., None], dtype=np.float32)).to(dev)
    weight_t = torch.from_numpy(np.ascontiguousarray(tr_weights, dtype=np.float32)).to(dev)
    levels_t = torch.tensor(QUANTILE_LEVELS, dtype=torch.float32, device=dev)
    rng_gen = torch.Generator().manual_seed(int(seed))

    best_score = float("inf")
    best_epoch = -1
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    curve: list[float] = []

    for epoch in range(int(epochs)):
        model.train()
        if hasattr(model, "set_epoch"):
            model.set_epoch(epoch)
        perm = torch.randperm(n_tr, generator=rng_gen).to(dev)
        for start in range(0, n_tr, int(batch_size)):
            idx = perm[start : start + int(batch_size)]
            batch = {k: v[idx] for k, v in tr_inputs_t.items()}
            batch["target_price"] = target_t[idx]
            batch["target_quantile"] = target_t[idx]
            batch["target_price_raw"] = actual_t[idx]
            bw = weight_t[idx]

            optimizer.zero_grad(set_to_none=True)
            q_out, full_out = _forward(model, kind, batch)
            if criterion is not None:
                loss_dict = criterion(
                    full_out,
                    batch["history_values"],
                    batch["target_price"],
                    batch["target_quantile"],
                    batch["target_price_raw"],
                )
                loss = loss_dict["total"]
                if beta_sigma > 0.0:
                    err = batch["target_quantile"] - full_out["quantile_forecast"]
                    pb = torch.maximum(levels_t * err, (levels_t - 1.0) * err).mean(dim=(1, 2))
                    w_norm = bw / bw.mean().clamp_min(1e-8)
                    loss = loss + criterion.quantile_weight * ((w_norm - 1.0) * pb).mean()
            else:
                err = batch["target_quantile"] - q_out
                pb = torch.maximum(levels_t * err, (levels_t - 1.0) * err).mean(dim=(1, 2))
                if beta_sigma > 0.0:
                    loss = (bw * pb).sum() / bw.sum().clamp_min(1e-8)
                else:
                    loss = pb.mean()

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss in Route 3 ({kind}, epoch={epoch})")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        q_sel_loc, p_sel_loc = _predict_local_split(model, kind, sel_use, dev, int(batch_size))
        if transform is not None and sel_stats is not None:
            q_sel_raw, _ = transform.invert_predictions(q_sel_loc, sel_stats, point_local=p_sel_loc)
        else:
            q_sel_raw = np.sort(invert_target_values(q_sel_loc, sel_use.metadata, dtype=np.float64), axis=-1)

        sel_err = selection.actual[..., None] - q_sel_raw
        val_score = float(np.maximum(QUANTILE_LEVELS * sel_err, (QUANTILE_LEVELS - 1.0) * sel_err).mean())
        if not np.isfinite(val_score):
            raise FloatingPointError(f"Non-finite selection score in Route 3 ({kind}, epoch={epoch})")
        curve.append(val_score)

        if val_score < best_score:
            best_score = val_score
            best_epoch = epoch
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1

        if scheduler is not None:
            if lr_scheduler == "plateau":
                scheduler.step(val_score)
            else:
                scheduler.step()

        if stale >= int(patience):
            break

    if best_state is None:
        raise RuntimeError("fit_neural_route3 produced no valid checkpoint")

    model.load_state_dict(best_state)
    if hasattr(model, "set_epoch"):
        model.set_epoch(best_epoch)

    if save_checkpoint_path is not None:
        ckpt_p = Path(save_checkpoint_path)
        if not allow_test:
            assert_no_test_split_path(ckpt_p)
        ckpt_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_ckpt = ckpt_p.with_suffix(".pt.tmp")
        torch.save(
            {
                "kind": kind,
                "seed": int(seed),
                "mode": "GlobalZ" if route3_params is None else "Route3",
                "route3_params": None if route3_params is None else dict(route3_params),
                "transform_state": None if transform is None else transform.to_dict(),
                "best_epoch": int(best_epoch),
                "best_selection_pinball": float(best_score),
                "epochs_executed": len(curve),
                "model_state_dict": best_state,
            },
            tmp_ckpt,
        )
        tmp_ckpt.replace(ckpt_p)

    q_ev_loc, p_ev_loc = _predict_local_split(model, kind, ev_use, dev, int(batch_size))
    if transform is not None and ev_stats is not None:
        q_ev_raw, p_ev_raw = transform.invert_predictions(q_ev_loc, ev_stats, point_local=p_ev_loc)
    else:
        q_ev_raw = np.sort(invert_target_values(q_ev_loc, ev_use.metadata, dtype=np.float64), axis=-1)
        p_ev_raw = (
            invert_target_values(p_ev_loc, ev_use.metadata, dtype=np.float64)
            if p_ev_loc is not None
            else q_ev_raw[..., 2].copy()
        )

    if not np.isfinite(q_ev_raw).all():
        raise FloatingPointError(f"Non-finite eval predictions in Route 3 ({kind})")

    q_warm_raw = None
    if warm_use is not None:
        q_w_loc, p_w_loc = _predict_local_split(model, kind, warm_use, dev, int(batch_size))
        if transform is not None and warm_stats is not None:
            q_warm_raw, _ = transform.invert_predictions(q_w_loc, warm_stats, point_local=p_w_loc)
        else:
            q_warm_raw = np.sort(invert_target_values(q_w_loc, warm_use.metadata, dtype=np.float64), axis=-1)
        if not np.isfinite(q_warm_raw).all():
            raise FloatingPointError(f"Non-finite warmup predictions in Route 3 ({kind})")

    return {
        "eval_quantiles": q_ev_raw,
        "eval_point": p_ev_raw,
        "warmup_quantiles": q_warm_raw,
        "metadata": {
            "kind": kind,
            "seed": int(seed),
            "mode": "GlobalZ" if route3_params is None else "Route3",
            "route3_params": None if route3_params is None else dict(route3_params),
            "best_epoch": int(best_epoch),
            "best_selection_pinball": float(best_score),
            "epochs_executed": len(curve),
            "early_stopped": stale >= int(patience),
            "parameters": int(sum(p.numel() for p in model.parameters())),
        },
    }
