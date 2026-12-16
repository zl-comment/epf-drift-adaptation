"""2021 retrospective controls using trial zero only. No candidate selection.

python scripts/ae_revision/defaults2021.py --repo ../verified --archive ../archive \
    --split-cache ../out/split_cache --out ../out/defaults --device cuda:3

These defaults are independent of the unrecovered region-specific HPO winners.
Use --models linear mlp ddnn_jsu gatets_adapter to select a subset. A repeat
run verifies completed cells and fits only missing ones.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neural as dev
from forecasting.fair_hpo import DEFAULT_ANCHORS, _run_single_trial, sample_trials

MODELS = ("linear", "mlp", "ddnn_jsu", "gatets_adapter")
FOLD, SEED = "2021", 2026
TRAIN = dict(epochs=100, patience=15, batch_size=256, fit_internal_asinh=False)


def inputs(parts):
    return {
        role: dict(n=len(s), first_origin=int(s.origin_unix.min()),
                   last_target=int(s.target_time_unix.max()),
                   **{k: s.metadata[k] for k in ("sample_hash", "input_hash", "preprocessing_hash")})
        for role, s in parts.items()
    }


def fit_cell(args, parts, region, model, params, source_id):
    path = args.out / model / f"{region}_s{SEED}.json"
    pred = path.with_suffix(".npz")
    design = dict(fold=FOLD, seed=SEED, model=model, region=region, params=params,
                  source_fingerprint=source_id, training=TRAIN, trial=0, hpo=False,
                  splits=inputs(parts), calibration="none")
    if model == "gatets_adapter":
        design["attention"] = "math_sdpa" if torch.device(args.device).type == "cuda" else "native_cpu"
    if path.is_file():
        saved = json.loads(path.read_text())
        dev.require(saved["design"] == design and dev.digest(pred) == saved["predictions_sha256"],
                    f"Incompatible cached result at {path}. Choose a fresh --out directory.")
        return saved
    dev.require(not pred.exists(), f"Unpaired prediction file {pred}. Choose a fresh --out directory.")
    tr, es, ev = [parts[k] for k in dev.ROLES]
    config = dev.load_forecast_config(dev.CONFIG)
    config["project_root"] = str(args.repo)
    # Inputs are already materialised. The trial routine receives only training,
    # early-stopping and 2021 arrays, exactly as in the other development runs.
    print(f"Fitting {model}/{region}, trial 0, seed {SEED} on {args.device}", flush=True)
    reference, q, diag = _run_single_trial(
        model, params, tr, es, ev, config, seed=SEED, device=args.device, neural_overrides=TRAIN)
    if model == "ddnn_jsu":
        dev.require(diag.get("vst_mode") == "identity", "Unexpected DDNN-JSU price transform")
    sorted_q = np.sort(q.astype(np.float64, copy=False), axis=-1)
    metrics = dev.metrics(sorted_q, ev.actual)
    for key, name in (("qs", "qs"), ("mae", "mae"), ("cov80", "coverage_80"), ("cov90", "coverage_90")):
        np.testing.assert_allclose(metrics[key], reference[name], rtol=1e-10, atol=1e-10)
    metrics["rmse_pooled"] = reference["rmse_pooled"]
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = pred.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, quantiles=sorted_q, actual=ev.actual,
                        origin_unix=ev.origin_unix, target_time_unix=ev.target_time_unix,
                        quantile_levels=dev.QUANTILE_LEVELS)
    temporary.replace(pred)
    result = dict(design=design, metrics=metrics, details=diag,
                  predictions_sha256=dev.digest(pred), device=args.device,
                  torch=torch.__version__, numpy=np.__version__)
    dev.write_json(path, result)
    print(f"{region} {model} QS={metrics['qs']:.6f}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True, help="Directory with data/aemo_nem and data/aemo_exogenous")
    p.add_argument("--archive", type=Path, help="Accepted for CLI compatibility. No archived results are read.")
    p.add_argument("--split-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    args = p.parse_args()
    if len(set(args.models)) != len(args.models) or args.threads < 1:
        p.error("Use distinct models and a positive thread count")
    for path in (args.repo, args.split_cache, args.out):
        dev.assert_no_test_split_path(path.resolve())
    torch.set_num_threads(args.threads)
    sources = dev.source_hashes()
    sources[str(Path(__file__).resolve().relative_to(dev.ROOT))] = dev.digest(Path(__file__))
    source_id = dev.fingerprint(sources)
    params = {}
    for model in args.models:
        trial, = sample_trials(model, budget=1, seed=SEED)
        dev.require(trial == DEFAULT_ANCHORS[model], f"Trial 0 differs from the default for {model}")
        params[model] = trial
    tag = "" if set(args.models) == set(MODELS) else "_" + "_".join(sorted(args.models))
    report = dict(
        status="running", fold=FOLD, seed=SEED, regions=dev.REGIONS, trial=0, hpo=False,
        interpretation="Untuned retrospective controls, not the region-specific HPO finalists.",
        base_commit=dev.BASE, protocol_branch=dev.BRANCH, source_sha256=sources,
        run_base="1335401eaf4aed4b2f07197cb8f01683f6b97a93",
        run_branch="research/ae-v2-gatets-20261216",
        checkout=dev.git("rev-parse", "HEAD"), branch=dev.git("branch", "--show-current"),
        training=TRAIN, params=params, by_region={}, macro={})
    summary = args.out / f"summary{tag}.json"
    for region in dev.REGIONS:
        parts = dev.cached_splits(args, region, FOLD, sources)
        dev.require(len(parts["eval"]) == 8737, "Incomplete 2021 evaluation")
        for model in args.models:
            result = fit_cell(args, parts, region, model, params[model], source_id)
            scores = report["by_region"].setdefault(model, {})
            scores[region] = result["metrics"]
            if len(scores) == len(dev.REGIONS):
                report["macro"][model] = {
                    k: float(np.mean([scores[r][k] for r in dev.REGIONS]))
                    for k in (*dev.METRICS, "rmse_pooled")}
                print(f"{model} macro QS={report['macro'][model]['qs']:.6f}", flush=True)
            dev.write_json(summary, report)
        del parts
    report["status"] = "complete"
    dev.write_json(summary, report)
    print(summary, flush=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
