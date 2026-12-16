"""Retrospective rolling-tree sensitivity and CPU cost on pre-2023 data only.

Run from the repository root. A short run covers the first 42 days only.
Use --blocks 0 to include the whole fold. The simulation starts from a cold
calibrator on the first evaluation origin. This differs from the warm-start
historical tables. No selection or updates to official forecasts are made.

python scripts/ae_revision/tree.py --mode timing --regions NSW1 --out outputs/tree_time
python scripts/ae_revision/tree.py --mode both --regions NSW1 QLD1 TAS1 \
    --blocks 0 --workers 4 --threads 4 --out outputs/tree_dev
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs/fair_sota/fair_baseline_v1.yaml"
DOCS = ROOT / "docs/research"
R1 = DOCS / "route1_selection_frozen_20261204.json"
R2 = DOCS / "route2_selection_frozen_20261204.json"
REGIONS = ("NSW1", "QLD1", "TAS1")
FOLDS = {"2021": ("2021-01-01", "2022-01-01", "t_2015_2021"),
         "2022H2": ("2022-07-01", "2023-01-01", "t_2015_2022")}
VARIANTS = ("dual", "short180", "slow540", "uniform")
DAY = 86400
SEED = 2026


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def hardware():
    def read(name):
        path = Path(name)
        return path.read_text().splitlines() if path.exists() else []

    def query(*cmd):
        try:
            return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL,
                                           timeout=8, cwd=ROOT).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    cpu = next((s.split(":", 1)[1].strip() for s in read("/proc/cpuinfo")
                if s.startswith("model name")), platform.processor())
    return dict(cpu=cpu, logical_cpus=os.cpu_count(),
                available_cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                ram_bytes=os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
                cgroup_memory_limit=read("/sys/fs/cgroup/memory.max"),
                gpus=query("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"),
                platform=platform.platform(), python=platform.python_version(),
                git_head=query("git", "rev-parse", "HEAD"),
                branch=query("git", "branch", "--show-current"))


def get_timeline(args, region):
    import numpy as np
    import pandas as pd
    from forecasting.aligned_inputs import build_aligned_splits
    from forecasting.datasets import load_forecast_config
    from forecasting.drift_adaptation import TimelineMemmapCache

    start, stop, key = FOLDS[args.fold]
    begin = int(pd.Timestamp(start, tz="Australia/Brisbane").timestamp())
    end = int(pd.Timestamp(stop, tz="Australia/Brisbane").timestamp())
    cache = (args.cache_root or args.out / "cache") / region / key
    if (cache / "meta.json").is_file():
        tl = TimelineMemmapCache.load(cache)
    else:
        if args.cache_root:
            raise FileNotFoundError(f"Read-only cache missing at {cache}")
        cfg = load_forecast_config(CONFIG)
        if args.fold == "2021":
            bounds = cfg["data"]["split_boundaries"]
            bounds["train"]["end_exclusive"] = "2020-01-01"
            bounds["selection"] = dict(start="2020-01-01", end_exclusive=start)
            bounds["calibration"] = dict(start=start, end_exclusive=stop)
        cfg["data"]["load_end_exclusive"] = stop
        for section in cfg.values():
            if isinstance(section, dict):
                for field, val in section.items():
                    if isinstance(val, dict) and region in val and str(val[region]).startswith("data/"):
                        val[region] = str(args.data_root.resolve() / val[region][5:])
                    elif isinstance(val, str) and val.startswith("data/"):
                        section[field] = str(args.data_root.resolve() / val[5:])
        splits = build_aligned_splits(cfg, region, split_names=("train", "selection", "calibration"),
                                      end_exclusive=stop)
        ev = splits["calibration"].origin_unix
        tl = TimelineMemmapCache.from_splits(
            list(splits.values()), cache, region=region, timeline_id=key,
            fold_bounds={args.fold: (int(ev[0]), int(ev[-1]) + 1)}, warmup_bounds={})
    origins, times = tl.load_origin_unix(), tl.load_target_time_unix()
    if (tl.timeline_id != key or tl.region != region or tl.horizon != 24
            or not np.all(np.diff(origins) > 0) or times.max() >= end
            or not np.array_equal(times, origins[:, None] + 3600 * np.arange(24))):
        raise ValueError("Incompatible cache or dates outside the historical fold")
    idx = np.flatnonzero(origins >= begin)
    if not np.array_equal(origins[idx], np.arange(begin, end - 23 * 3600, 3600)):
        raise ValueError("Incomplete or misaligned development origins")
    return tl, origins, times, idx


def select_rounds(tl, origins, times, begin, params, threads, kernel):
    from forecasting.drift_adaptation.rolling_gbdt import _prepare_block0_fit_val
    from forecasting.drift_adaptation._lgbm_worker import select_all_horizons_rounds_task

    fit, val, weights = _prepare_block0_fit_val(
        origins, times, begin, mode="rolling_weighted", val_days=42, **kernel)
    task = dict(job_key=tl.region, horizon=24, fit_idx=fit, val_idx=val, w_fit=weights,
                x_path=str(tl.x_path), y_path=str(tl.y_path), lgb_params=params,
                seed=SEED, num_threads=threads, max_rounds=550, min_rounds=60,
                interval=20, patience=60)
    return select_all_horizons_rounds_task(task)[1]


def training_rows(origins, times, refit, kernel):
    import numpy as np
    from forecasting.drift_adaptation import compute_dual_window_weights

    days = kernel["window_long_days"]
    idx = np.flatnonzero((times[:, -1] <= refit - DAY) & (origins >= refit - days * DAY))
    if len(idx) < 200 or times[idx, -1].max() > refit - DAY:
        raise ValueError("Invalid causal training set")
    if kernel.get("uniform"):
        return idx, np.ones(len(idx), np.float32), None
    opts = {k: v for k, v in kernel.items() if k != "window_long_days"}
    weights = compute_dual_window_weights(origins[idx], refit, **opts)
    # The original API rejects a zero floor. Reproduce the two normalisations
    # without clipping and check bitwise equality before reusing predictions.
    age = (refit - origins[idx]) / DAY
    f = opts["alpha_fast"]
    u = (1 - f) * np.exp(-age / opts["tau_slow_days"]) + f * np.exp(-age / opts["tau_fast_days"])
    u /= u.mean()
    if not np.array_equal(weights, (u / u.mean()).astype(np.float32)):
        raise AssertionError("Zero-floor and configured weights differ; cannot reuse forecasts")
    return idx, weights, float(u.min())


def timed_refit(task, aci, repeats):
    """Keep all boosters in RAM and time prediction of one complete day per call."""
    import lightgbm as lgb
    import numpy as np
    from forecasting.drift_adaptation import calibrate_trajectory_ls_aci
    from forecasting.drift_adaptation._lgbm_worker import QUANTILE_LEVELS
    from forecasting.drift_adaptation.online_calibrator import _project_monotonic_from_median

    x = np.load(task["x_path"], mmap_mode="r")
    y = np.load(task["y_path"], mmap_mode="r")
    ev = task["ev_idx"]
    threads = task["num_threads"]
    params = dict(bagging_freq=1, verbosity=-1, force_col_wise=True, feature_pre_filter=False,
                  num_threads=threads, seed=task["seed"], **task["lgb_params"])
    start = perf_counter()
    train_x = np.ascontiguousarray(x[task["tr_idx"]], dtype=np.float32)
    train_y = np.ascontiguousarray(y[task["tr_idx"]], dtype=np.float64)
    # Mirror fit_predict_full_block_multi_slice_task, retaining the boosters.
    dtrain = lgb.Dataset(train_x, label=train_y[:, 0].copy(), weight=task["w_tr"],
                         params=dict(force_col_wise=True, feature_pre_filter=False,
                                     min_data_in_leaf=params["min_child_samples"]),
                         free_raw_data=False).construct()
    models = []
    for h, rounds in enumerate(task["selected_rounds"]):
        if h:
            dtrain.set_label(train_y[:, h].copy())
        for level in QUANTILE_LEVELS:
            models.append(lgb.train(dict(params, objective="quantile", alpha=level),
                                    dtrain, num_boost_round=rounds))
    refit_s = perf_counter() - start

    def predict(batch):
        pred = np.column_stack([m.predict(batch, num_threads=threads) for m in models])
        raw = pred.reshape(len(batch), 24, 5) * task["target_std"] + task["target_mean"]
        return np.sort(raw, axis=-1)

    xe = np.ascontiguousarray(x[ev], dtype=np.float32)
    raw = predict(xe)
    actual = np.load(Path(task["y_path"]).with_name("actual.npy"), mmap_mode="r")[ev]
    origins = np.load(Path(task["y_path"]).with_name("origin_unix.npy"))[ev]
    calibrated, state = calibrate_trajectory_ls_aci(raw, actual, origins, **aci)
    # In the first uninterrupted 42-day block, exactly one origin matures at
    # each step after day 1. Take the prior state from the validated replay.
    residuals = actual - raw[..., 2]
    lower, upper = np.log([0.65, 2.2])
    rate = np.array([0.05, 0.10, 0.10, 0.05])
    raw_ms, total_ms = [], []
    for i in range(-5, repeats):
        t = 28 * 24 + i % (len(ev) - 28 * 24)
        j = t - 24
        start = perf_counter()
        q = predict(xe[t:t + 1])[0]
        predicted = perf_counter()
        prev = np.r_[state["kappa_neg"][t - 1], state["kappa_pos"][t - 1]]
        misses = np.r_[(actual[j, :, None] < calibrated[j, :, :2]).mean(axis=0),
                       (actual[j, :, None] > calibrated[j, :, 3:]).mean(axis=0)]
        log_k = (1 - aci["rho"]) * np.log(prev) + aci["eta"] * (misses - rate)
        k = np.exp(np.clip(log_k, lower, upper))
        median = np.median(residuals[t - aci["w_loc"] * 24 + 1:j + 1], axis=0)
        center = q[:, 2:3] + aci["beta_loc"] * np.clip(median[:, None], -aci["c_loc"], aci["c_loc"])
        left = center - k[:2] * np.maximum(2., q[:, 2:3] - q[:, :2])
        right = center + k[2:] * np.maximum(2., q[:, 3:] - q[:, 2:3])
        online = _project_monotonic_from_median(np.column_stack((left, center, right)))
        done = perf_counter()
        np.testing.assert_allclose(q, raw[t], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(online, calibrated[t], rtol=1e-10, atol=1e-8)
        if i >= 0:
            raw_ms.append(1000 * (predicted - start))
            total_ms.append(1000 * (done - start))

    def stats(values):
        return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)),
                    mean_ms=float(np.mean(values)), samples_ms=values)

    return raw, dict(refit_s=refit_s, models=len(models), train_rows=len(train_x),
                     n_features=train_x.shape[1], warmup=5, calls=repeats,
                     raw=stats(raw_ms), with_aci=stats(total_ms))


def score(q, y):
    import numpy as np
    from forecasting.drift_adaptation._lgbm_worker import QUANTILE_LEVELS

    levels = np.array(QUANTILE_LEVELS)
    err = y[..., None] - q
    qs = (2 * np.maximum(levels * err, (levels - 1) * err)).mean(axis=-1)
    inside = (y >= q[..., 1]) & (y <= q[..., 3])
    width = q[..., 3] - q[..., 1]
    high = y >= 300
    return dict(qs=float(qs.mean()), mae=float(np.abs(err[..., 2]).mean()),
                cov80=float(inside.mean()), width80=float(width.mean()),
                cov90=float(((y >= q[..., 0]) & (y <= q[..., 4])).mean()),
                high_count=int(high.sum()), high_qs=float(qs[high].mean()) if high.any() else None,
                high_cov80=float(inside[high].mean()) if high.any() else None,
                high_width80=float(width[high].mean()) if high.any() else None)


def run_region(args, region, kernels, aci):
    import numpy as np
    from forecasting.drift_adaptation import calibrate_trajectory_ls_aci, create_spawn_pool
    from forecasting.drift_adaptation._lgbm_worker import fit_predict_full_block_multi_slice_task

    hpo = args.frozen_root / "backbone_hpo" / region / "lightgbm_frozen_best.json"
    params = json.loads(hpo.read_text())["params"]
    tl, origins, times, idx = get_timeline(args, region)
    if args.blocks:
        idx = idx[:args.blocks * 42 * 24]
    blocks = [idx[i:i + 1008] for i in range(0, len(idx), 1008)]
    info = dict(hpo_sha256=sha(hpo), hpo=params, preprocessing_hash=tl.preprocessing_hash,
                timeline={p.name: sha(p) for p in [tl.x_path, tl.y_path, tl.origin_path,
                                                   tl.actual_path, tl.target_time_path]},
                n_origins=len(idx), n_blocks=len(blocks), block_details=[])
    print(f"{region} selecting shared rounds on purged prior data", flush=True)
    start = perf_counter()
    rounds = select_rounds(tl, origins, times, int(origins[idx[0]]), params, args.threads, kernels["dual"])
    info.update(selection_s=perf_counter() - start, rounds=rounds)
    jobs, results = [], {}
    for b, ev in enumerate(blocks):
        refit = int(origins[ev[0]])
        for name, kernel in kernels.items():
            tr, weights, minimum = training_rows(origins, times, refit, kernel)
            info["block_details"].append(dict(block=b, variant=name, origin=refit, rows=len(tr),
                                              max_target=int(times[tr, -1].max()), min_before_floor=minimum))
            job = dict(job_id=(name, b), tr_idx=tr, ev_idx=ev, w_tr=weights,
                       x_path=str(tl.x_path), y_path=str(tl.y_path), selected_rounds=rounds,
                       target_mean=tl.target_mean, target_std=tl.target_std, lgb_params=params,
                       seed=SEED, num_threads=args.threads)
            if args.mode != "ablate" and b == 0 and name == "dual":
                print(f"{region} timing one 120-model refit and {args.repeats} one-origin calls", flush=True)
                results[name, b], info["timing"] = timed_refit(job, aci, args.repeats)
                write_json(args.out / f"{region}_timing.json", info)
            else:
                jobs.append(job)
    if jobs:
        with create_spawn_pool(min(len(jobs), args.workers), args.threads) as pool:
            for k, result in enumerate(pool.imap_unordered(fit_predict_full_block_multi_slice_task, jobs), 1):
                results[result["job_id"]] = result["quantiles"]
                print(f"{region} {result['job_id']} ({k}/{len(jobs)})", flush=True)
    y = tl.load_actual()[idx]
    info["scores"] = {}
    data = dict(origin_unix=origins[idx], target_time_unix=times[idx], actual=y)
    for name in kernels:
        q = np.concatenate([results[name, b] for b in range(len(blocks))])
        if q.shape != (len(idx), 24, 5) or not np.isfinite(q).all():
            raise ValueError(f"Invalid forecasts for {name}")
        calibrated = calibrate_trajectory_ls_aci(q, y, origins[idx], **aci)[0]
        data[name] = q
        data[name + "_aci"] = calibrated
        info["scores"][name] = dict(raw=score(q, y), ls_aci=score(calibrated, y))
    np.savez_compressed(args.out / f"{region}.npz", **data)
    write_json(args.out / f"{region}.json", info)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("timing", "ablate", "both"), default="both")
    p.add_argument("--fold", choices=FOLDS, default="2022H2")
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=["NSW1"])
    p.add_argument("--blocks", type=int, default=1, help="42-day blocks from fold start, 0 for all")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--data-root", type=Path, default=ROOT / "data")
    p.add_argument("--cache-root", type=Path, help="Read existing Route 1 cache/<region>/t_2015_YYYY")
    p.add_argument("--frozen-root", type=Path,
                   default=ROOT.parent / "hugging-face/epf-drift-adaptation-v1/frozen_configs")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.blocks < 0 or min(args.workers, args.threads, args.repeats) < 1:
        p.error("Invalid counts")
    if args.mode == "timing" and args.blocks != 1:
        p.error("Timing uses a single 42-day block")
    if len(set(args.regions)) != len(args.regions):
        p.error("Duplicate regions")
    os.environ.update(OMP_NUM_THREADS=str(args.threads), MKL_NUM_THREADS=str(args.threads),
                      OPENBLAS_NUM_THREADS="1")
    import lightgbm as lgb
    import numpy as np
    from forecasting.drift_adaptation import assert_no_test_split_path

    for path in (args.out, args.frozen_root, args.cache_root, args.data_root):
        if path:
            assert_no_test_split_path(path.resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        p.error("Choose an empty output directory to keep existing runs intact")
    winner = json.loads(R1.read_text())["R1_Winner"]
    if winner["name"] != "roll42_balanced" or winner["params"]["refit_days"] != 42:
        raise ValueError("Unexpected frozen model")
    dual = {k: winner["params"][k] for k in ("window_long_days", "tau_slow_days", "tau_fast_days",
                                             "alpha_fast", "min_weight")}
    kernels = dict(dual=dual)
    if args.mode != "timing":
        kernels.update(short180=dict(dual, window_long_days=180), slow540=dict(dual, alpha_fast=0.0),
                       uniform=dict(window_long_days=730, uniform=True))
    aci = json.loads(R2.read_text())["ls_aci"]["winner_params"]
    sources = [Path(__file__).resolve(), CONFIG, R1, R2, *sorted((ROOT / "forecasting").rglob("*.py"))]
    report = dict(options=vars(args), seed=SEED, hardware=hardware(), lightgbm=lgb.__version__,
                  numpy=np.__version__, source_sha256={str(f.relative_to(ROOT)): sha(f) for f in sources},
                  kernels=kernels, aci=aci, regions={},
                  protocol="Cold start, retrospective, common baseline-selected rounds, no test tuning",
                  timing_scope="Prebuilt features, resident models, one 24x5 forecast, with/without delayed "
                               "LS-ACI update. Refit includes matrix slicing and binning, excludes round "
                               "selection, prediction, data loading and external I/O.")
    write_json(args.out / "run.json", report)
    for region in args.regions:
        report["regions"][region] = run_region(args, region, kernels, aci)
    report["macro"] = {}
    for name in kernels:
        report["macro"][name] = {}
        for transform in ("raw", "ls_aci"):
            rows = [r["scores"][name][transform] for r in report["regions"].values()]
            report["macro"][name][transform] = {
                k: (None if any(row[k] is None for row in rows) else float(np.mean([r[k] for r in rows])))
                for k in rows[0] if k != "high_count"}
    write_json(args.out / "summary.json", report)
    print(json.dumps(report["macro"], indent=2))


if __name__ == "__main__":
    main()
