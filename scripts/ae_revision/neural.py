"""Retrospective development folds only. No hyperparameter search or test evaluation.

Example (start in the project root):
python scripts/ae_revision/neural.py --repo . --archive /path/to/epf-drift-adaptation-v1 \
  --out outputs/ae_dev --models dlinear --folds 2021 2022H2 --seeds 2026 --device cuda:0

For the 2021 baseline use --models timexer --folds 2021 --arms global.
Workers may share a cache and output directory if assigned disjoint jobs.
Use --summarize-only with the desired regions/seeds to pool workers' results.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from forecasting.aligned_inputs import AlignedSplit, INPUT_KEYS, build_aligned_splits, invert_target_values
from forecasting.aligned_scoring import QUANTILE_LEVELS
from forecasting.datasets import load_forecast_config
from forecasting.drift_adaptation import robust_anchor_norm as norm
from forecasting.drift_adaptation.online_calibrator import assert_no_test_split_path
from forecasting.fair_hpo import DEFAULT_ANCHORS, _run_single_trial, purge_split_for_hpo
from run_route3_dev_validation import (
    _attach_predispatch_meta, _build_model_config, _concat_splits, _slice_split,
)

BASE = "0313d2022592900bbb1c5d30aaeffe49c0d73f2f"
BRANCH = "research/ae-v2-server93-20261216"
CONFIG = ROOT / "configs/fair_sota/fair_baseline_v1.yaml"
REGIONS = ("NSW1", "QLD1", "TAS1")
FOLDS = {"2020": ("2020-01-01", "2021-01-01"), "2021": ("2021-01-01", "2022-01-01"),
         "2022H1": ("2022-01-01", "2022-07-01"), "2022H2": ("2022-07-01", "2023-01-01")}
ROLES = ("train", "early_stop", "eval")
TREES = ("xgboost", "lightgbm")
MODELS = ("dlinear", "patchtst", "full", "timexer", *TREES)
FACTORIAL = {"plain": (0., False), "anchor": (.35, False),
             "compress": (0., True), "both": (.35, True)}
ARMS = (*FACTORIAL, "global", "revin")
METRICS = ("qs", "mae", "cov80", "cov90", "width80", "width90")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hashes():
    paths = [Path(__file__).resolve(), CONFIG, ROOT / "scripts/run_route3_dev_validation.py"]
    for folder in ("forecasting", "src"):
        paths.extend((ROOT / folder).rglob("*.py"))
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def write_json(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def unix(day):
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone(timedelta(hours=10))).timestamp())


def check_splits(parts, reg, fold):
    start, stop = map(unix, FOLDS[fold])
    require(stop <= unix("2023-01-01"), "Forbidden scoring period")
    for role, sp in parts.items():
        m = sp.metadata
        require(m["region"] == reg and m["split"] != "test" and m["price_transform"] == "identity",
                f"Invalid {reg} {fold} {role} metadata")
        require(np.all(np.diff(sp.origin_unix) > 0) and sp.target_time_unix.max() < stop,
                f"Invalid {role} timeline")
        require(np.array_equal(sp.target_time_unix, sp.origin_unix[:, None] + 3600 * np.arange(24)),
                f"Invalid {role} targets")
        require("predispatch_rrp_index" in m and sp.inputs["history_values"].shape[1] == 72,
                f"Missing predispatch or historical input for {role}")
    train, es, ev = [parts[k] for k in ROLES]
    require(train.target_time_unix.max() < es.origin_unix.min()
            and es.target_time_unix.max() < ev.origin_unix.min(), "Overlapping labels")
    require(np.array_equal(ev.origin_unix, np.arange(start, stop - 23 * 3600, 3600)),
            "Incomplete evaluation period")


def make_splits(args, reg, fold):
    """Use Route 3 windows and embargoes, with current fold-specific imputation."""
    cfg = load_forecast_config(CONFIG)
    cfg["project_root"] = str(args.repo)
    data = cfg["data"]
    # Remove the held-out split from the loader before any data are materialized.
    bounds = data["split_boundaries"]
    if fold in ("2020", "2021"):
        bounds = {"train": dict(start="2015-01-01", end_exclusive="2020-01-01"),
                  "selection": dict(start="2020-01-01", end_exclusive="2021-01-01"),
                  "calibration": dict(start="2021-01-01", end_exclusive="2022-01-01")}
    names = ["train", "selection"]
    if fold in ("2021", "2022H2"):
        names.append("calibration")
    data.update(split_boundaries={k: bounds[k] for k in names}, split_names=names,
                load_end_exclusive=FOLDS[fold][1])
    original = build_aligned_splits(cfg, reg, split_names=names)
    tr, sel = original["train"], original["selection"]
    ev = original[names[-1]]
    if fold == "2022H2":
        # Only the first 60% is used for stopping. No post-hoc calibration here.
        es, _ = purge_split_for_hpo(sel)
        es = replace(es, dataset=sel.dataset)
    else:
        if fold == "2021":
            tr = _concat_splits([tr, sel], label="hist_2015_2020")
            warm = np.searchsorted(tr.origin_unix, ev.origin_unix[0] - 56 * 86400)
            end = int(np.searchsorted(tr.target_time_unix[:, -1], tr.origin_unix[warm]))
            start = int(np.searchsorted(tr.origin_unix, tr.origin_unix[end - 1] - 42 * 86400))
        else:
            end, start = len(tr), len(tr) - 42 * 24
        es = _slice_split(tr, start, end, label=f"early_stop_{fold}")
        train_end = int(np.searchsorted(tr.target_time_unix[:, -1], es.origin_unix[0]))
        tr = _slice_split(tr, 0, train_end, label=f"train_{fold}")
    return {k: replace(_attach_predispatch_meta(v), dataset=None)
            for k, v in zip(ROLES, (tr, es, ev))}


def cached_splits(args, reg, fold, sources):
    """Pickle-free cache. Never reuse potentially stale historical split files."""
    relevant = {k: v for k, v in sources.items() if k in {
        "forecasting/datasets.py", "forecasting/aligned_inputs.py", "forecasting/fair_hpo.py",
        "scripts/run_route3_dev_validation.py", "scripts/ae_revision/neural.py",
        str(CONFIG.relative_to(ROOT))}}
    cfg = load_forecast_config(CONFIG)
    paths = {section["region_files"][reg] for section in cfg.values()
             if isinstance(section, dict) and "region_files" in section}
    paths.add(cfg["origin_context"]["path"])
    identity = {p: [(args.repo / p).stat().st_size, (args.repo / p).stat().st_mtime_ns]
                for p in paths}
    suffix = fingerprint([relevant, identity])[:16]
    cache = args.split_cache / f"dev_{reg}_{fold}_{suffix}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if cache.exists():
            parts = {}
            with np.load(cache, allow_pickle=False) as z:
                for k in ROLES:
                    parts[k] = AlignedSplit(
                        inputs={name: z[f"{k}_{name}"] for name in INPUT_KEYS},
                        actual=z[k + "_actual"], target=z[k + "_target"],
                        origin_unix=z[k + "_origin_unix"], target_time_unix=z[k + "_target_time_unix"],
                        metadata=json.loads(str(z[k + "_meta"].item())))
            check_splits(parts, reg, fold)
            return parts
        print(f"Preparing {reg} {fold}", flush=True)
        parts = make_splits(args, reg, fold)
        check_splits(parts, reg, fold)
        arrays = {}
        for k, sp in parts.items():
            arrays.update({f"{k}_{name}": sp.inputs[name] for name in INPUT_KEYS})
            for name in ("actual", "target", "origin_unix", "target_time_unix"):
                arrays[f"{k}_{name}"] = getattr(sp, name)
            arrays[k + "_meta"] = np.array(json.dumps(sp.metadata))
        temp = cache.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(temp, **arrays)
        temp.replace(cache)
        return parts


class PriceRevIN(norm.RobustAnchorTransform):
    """Reversible 72-hour mean/std scaling, no learned affine or tail treatment.

    Target, price history and predispatch use the same price scale. The backbone
    keeps its native layers. Network training and stopping remain identical.
    """

    def fit(self, train_split):
        require(train_split.metadata["split"] != "test", "Forbidden training split")
        return self

    def transform_split(self, split, *, include_targets=True, allow_test=False):
        require(not allow_test and split.metadata["split"] != "test", "Forbidden split")
        hist = invert_target_values(split.inputs["history_values"][..., 0], split.metadata,
                                    dtype=np.float64)
        idx, pd = norm.extract_raw_predispatch_rrp(split)
        require(pd is not None and idx is not None, "Missing predispatch price")
        center = hist.mean(axis=1, keepdims=True)
        scale = np.sqrt(hist.var(axis=1, keepdims=True) + 1e-5)
        anchor = np.broadcast_to(center, split.actual.shape)
        x = dict(split.inputs)
        for k in ("history_values", "future_exogenous"):
            x[k] = x[k].copy()
        x["history_values"][..., 0] = (hist - center) / scale
        x["future_exogenous"][..., idx] = (pd - center) / scale
        target = ((split.actual - anchor) / scale).astype(np.float32) if include_targets else split.target
        m = dict(split.metadata, target_mean=0., target_std=1., standardization="price_revin_no_affine")
        stats = norm.LocalAnchorStats(center, scale, anchor, np.ones(len(split), dtype=np.float32))
        return replace(split, inputs=x, metadata=m, target=target), stats


def arm_parameters(arm):
    if arm == "global":
        return None
    if arm == "revin":
        return {}
    gamma, compress = FACTORIAL[arm]
    # The implementation is identity inside the price threshold. 1e30 is
    # strictly above the observed range and avoids non-JSON infinity.
    return dict(gamma_pd=gamma, tau_price=6. if compress else 1e30,
                tau_exog=4.5 if compress else None, c_pd=8., sigma_floor=10., beta_sigma=0.)


def frozen_params(args, reg, model):
    paths = (args.archive / "frozen_configs/backbone_hpo" / reg / f"{model}_frozen_best.json",
             args.repo / "outputs/fair_hpo_v3" / reg / model / "frozen_best.json")
    for p in paths:
        assert_no_test_split_path(p.resolve())
        if p.is_file():
            data = json.loads(p.read_text())
            require(data["model"] == model, f"Wrong architecture in {p}")
            return data["params"], digest(p)
    if model == "full" and reg in ("QLD1", "TAS1"):
        return DEFAULT_ANCHORS["full"], "DEFAULT_ANCHORS"
    raise FileNotFoundError(f"Missing frozen parameters for {model}/{reg}: {paths}")


def fit(args, parts, model, params, arm, seed):
    tr, es, ev = [parts[k] for k in ROLES]
    config = load_forecast_config(CONFIG)
    if model in TREES:
        _, q, details = _run_single_trial(model, params, tr, es, ev, config, seed=seed,
                                          device=args.device, tree_overrides={"n_jobs": args.threads})
        return np.sort(q, axis=-1), details
    cfg, lr, wd, scheduler = _build_model_config(config, model, params)
    # The existing trainer constructs its transform by name. Restrict injection
    # to this single-process fit and restore it even if the optimizer raises.
    context = patch.object(norm, "RobustAnchorTransform", PriceRevIN) if arm == "revin" else nullcontext()
    with context:
        result = norm.fit_neural_route3(
            model, tr, es, ev, cfg, route3_params=arm_parameters(arm), seed=seed,
            batch_size=args.batch_size, epochs=args.epochs, patience=args.patience,
            learning_rate=lr, weight_decay=wd, lr_scheduler=scheduler,
            device=args.device, allow_test=False)
    info = dict(result["metadata"], mode=arm)
    return result["eval_quantiles"], info


def metrics(q, y):
    require(q.shape == (*y.shape, 5) and np.isfinite(q).all() and np.all(np.diff(q, axis=-1) >= 0),
            "Invalid predictions")
    err = y[..., None] - q
    scores = {"qs": float(2 * np.maximum(QUANTILE_LEVELS * err, (QUANTILE_LEVELS - 1) * err).mean()),
              "mae": float(np.abs(err[..., 2]).mean())}
    for level, i in ((80, 1), (90, 0)):
        lo, hi = q[..., i], q[..., 4-i]
        scores[f"cov{level}"] = float(((lo <= y) & (y <= hi)).mean())
        scores[f"width{level}"] = float((hi - lo).mean())
    return scores


def run_job(args, sources, parts, reg, fold, model, arm, seed):
    path = args.out / fold / model / arm / f"{reg}_s{seed}.json"
    predictions = path.with_suffix(".npz")
    params, origin = frozen_params(args, reg, model)
    design = dict(region=reg, fold=fold, model=model, arm=arm, seed=seed,
                  architecture=params, config_sha256=origin, transform=arm_parameters(arm),
                  training=None if model in TREES else dict(
                      epochs=args.epochs, patience=args.patience, batch_size=args.batch_size),
                  source_fingerprint=fingerprint(sources))
    if path.exists():
        previous = json.loads(path.read_text())
        require(design == previous["design"] and digest(predictions) == previous["predictions_sha256"],
                f"Incompatible cached result at {path}. Use another --out.")
        if parts is not None:
            require(all(previous["splits"][k]["input_hash"] == sp.metadata["input_hash"]
                        and previous["splits"][k]["sample_hash"] == sp.metadata["sample_hash"]
                        for k, sp in parts.items()), f"Changed input files for {path}")
        return previous
    if args.summarize_only:
        raise FileNotFoundError(path)
    require(not predictions.exists(), f"Orphaned result at {predictions}. Use another --out.")
    print(f"Fitting {reg} {fold} {model} {arm} {seed} on {args.device}", flush=True)
    q, info = fit(args, parts, model, params, arm, seed)
    ev = parts["eval"]
    scores = metrics(q, ev.actual)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temp, quantiles=q, actual=ev.actual, origin_unix=ev.origin_unix,
                        target_time_unix=ev.target_time_unix, quantile_levels=QUANTILE_LEVELS)
    temp.replace(predictions)
    splits = {k: dict(n=len(sp), first_origin=int(sp.origin_unix[0]),
                      last_target=int(sp.target_time_unix.max()),
                      **{key: sp.metadata.get(key) for key in (
                          "sample_hash", "input_hash", "preprocessing_hash", "exogenous_imputation_contracts")})
              for k, sp in parts.items()}
    row = dict(design=design, details=info, splits=splits, metrics=scores,
               predictions_sha256=digest(predictions), device=args.device, torch=torch.__version__,
               numpy=np.__version__, checkout=git("rev-parse", "HEAD"), branch=git("branch", "--show-current"),
               base_commit=BASE, protocol_branch=BRANCH)
    write_json(path, row)
    print(f"{path}: QS={scores['qs']:.5f}", flush=True)
    return row


def summarize(args, rows, sources):
    pooled, contrasts = {}, {}
    for fold in args.folds:
        for model in args.models:
            group = pooled[f"{fold}/{model}"] = {}
            for arm in args.arms:
                per_seed = {
                    seed: {k: float(np.mean([rows[fold, model, arm, reg, seed]["metrics"][k]
                                             for reg in args.regions])) for k in METRICS}
                    for seed in args.seeds}
                group[arm] = {"per_seed": per_seed, "mean": {
                    k: float(np.mean([v[k] for v in per_seed.values()])) for k in METRICS}}
            if set(FACTORIAL) <= set(group):
                contrasts[f"{fold}/{model}"] = {}
                for k in METRICS:
                    a, b, c, d = [group[x]["mean"][k] for x in FACTORIAL]
                    contrasts[f"{fold}/{model}"][k] = dict(
                        anchor_without_compression=b-a, anchor_with_compression=d-c,
                        compression_without_anchor=c-a, compression_with_anchor=d-b,
                        interaction=d-c-b+a)
    selection = dict(folds=args.folds, models=args.models, arms=args.arms,
                     regions=args.regions, seeds=args.seeds)
    filename = args.out / f"summary_{fingerprint(selection)[:12]}.json"
    write_json(filename, dict(selection=selection, results=pooled, contrasts=contrasts,
                              source_sha256=sources, base_commit=BASE, protocol_branch=BRANCH,
                              interpretation="Retrospective development folds. Architecture settings "
                              "were selected using 2022 data. No independent out-of-time claim."))
    print(filename, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT, help="Root containing data/aemo_nem and data/aemo_exogenous")
    p.add_argument("--archive", type=Path, required=True, help="Model archive root. Only frozen_configs are used.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split-cache", type=Path)
    p.add_argument("--folds", nargs="+", choices=tuple(FOLDS), default=["2021", "2022H2"])
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    p.add_argument("--seeds", nargs="+", type=int, default=[2026])
    p.add_argument("--models", nargs="+", choices=MODELS, default=["dlinear"])
    p.add_argument("--arms", nargs="+", choices=ARMS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=256)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    args.split_cache = args.split_cache or args.out / "split_cache"
    for path in (args.repo, args.archive, args.out, args.split_cache):
        assert_no_test_split_path(path.resolve())
    args.arms = args.arms or (["global"] if any(m in (*TREES, "timexer") for m in args.models) else list(ARMS))
    if any(m in TREES for m in args.models) and args.arms != ["global"]:
        p.error("Use --arms global for fixed tree controls")
    for field in ("folds", "regions", "seeds", "models", "arms"):
        values = getattr(args, field)
        require(len(values) == len(set(values)), f"Duplicate values in {field}")
    require(min(args.epochs, args.patience, args.batch_size, args.threads) > 0, "Invalid training budget")
    torch.set_num_threads(args.threads)
    sources = source_hashes()
    rows = {}
    for fold in args.folds:
        for reg in args.regions:
            parts = None if args.summarize_only else cached_splits(args, reg, fold, sources)
            if not args.prepare_only:
                for model in args.models:
                    for arm in args.arms:
                        for seed in args.seeds:
                            key = fold, model, arm, reg, seed
                            rows[key] = run_job(args, sources, parts, reg, fold, model, arm, seed)
            del parts
    if rows:
        summarize(args, rows, sources)


if __name__ == "__main__":
    main()
