"""Rolling LEAR + CP on the fixed 2021 historical fold (8,737 origins per region).

python scripts/ae_revision/lear2021.py --repo . --out outputs/ae_revision/lear2021 \
    --workers 3 --block-workers 4

Independent weekly point fits may run in parallel. Apply CP in chronological
order using only mature, out-of-sample residuals. Repeating the command can
resume the same run from completed weeks. No test-period evaluation option.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CONFIG = ROOT / "configs/fair_sota/fair_baseline_v1.yaml"
REGIONS = ("NSW1", "QLD1", "TAS1")
DAY = 86400
AEST = timezone(timedelta(hours=10))
START = int(datetime(2021, 1, 1, tzinfo=AEST).timestamp())
STOP = int(datetime(2022, 1, 1, tzinfo=AEST).timestamp())
BOUNDS = {
    "train": dict(start="2015-01-01", end_exclusive="2020-01-01"),
    "selection": dict(start="2020-01-01", end_exclusive="2021-01-01"),
    "calibration": dict(start="2021-01-01", end_exclusive="2022-01-01"),
}
WINDOWS = (84, 365)
CP_DAYS = 56


def write_json(path, data):
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git(*args):
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_fold(repo, region):
    import numpy as np
    from forecasting.aligned_inputs import build_aligned_splits
    from forecasting.datasets import load_forecast_config
    from forecasting.lear.rolling import combine_splits_chronologically

    config = load_forecast_config(CONFIG)
    config["project_root"] = str(repo)
    config["data"].update(split_names=list(BOUNDS), split_boundaries=BOUNDS,
                          load_end_exclusive="2022-01-01")
    split = build_aligned_splits(config, region, split_names=tuple(BOUNDS),
                                 end_exclusive="2022-01-01")
    evaluation = split["calibration"]
    timeline = combine_splits_chronologically([split[key] for key in BOUNDS])
    if (not np.array_equal(evaluation.origin_unix, np.arange(START, STOP - 23 * 3600, 3600))
            or not np.array_equal(timeline.target_time_unix,
                                  timeline.origin_unix[:, None] + 3600 * np.arange(24))
            or timeline.target_time_unix.max() >= STOP
            or timeline.raw_predispatch_rrp is None):
        raise ValueError(f"{region}: incomplete 2021 fold, invalid delivery times or missing predispatch")
    hashes = {role: {k: s.metadata[k] for k in ("sample_hash", "input_hash", "preprocessing_hash")}
              for role, s in split.items()}
    return timeline, evaluation, hashes


def fit_week(timeline, start, end, cache, signature):
    """Point fits are independent across weeks, including the eight warm-up weeks."""
    import numpy as np
    from forecasting.lear.model import DEFAULT_ALPHA_GRID
    from forecasting.lear.rolling import _fit_window_point_block_clean

    path = cache / f"{start}.npz"
    origins = timeline.origin_unix
    block = np.flatnonzero((origins >= start) & (origins < end))
    if not len(block) or int(origins[block[0]]) != start:
        raise ValueError("Weekly schedule mismatch")
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if (str(saved["signature"]) != signature or not np.array_equal(saved["rows"], block)
                    or saved["point"].shape != (len(block), 24) or not np.isfinite(saved["point"]).all()):
                raise ValueError(f"Incompatible checkpoint: {path}")
        return path
    fits, transformations, history = [], [], []
    for days in WINDOWS:
        tr = np.flatnonzero((timeline.target_time_unix[:, -1] <= start - 3600) &
                            (origins >= start - days * DAY))
        if len(tr) < 12 or timeline.target_time_unix[tr, -1].max() >= start:
            raise ValueError("Insufficient or overlapping LEAR history")
        forecast, pt, _, _ = _fit_window_point_block_clean(
            timeline, tr, block, alphas=np.asarray(DEFAULT_ALPHA_GRID, dtype=np.float64),
            max_iter=5000, tol=1e-4, include_daily_stats=True)
        fits.append(forecast)
        transformations.append((pt.location, pt.scale))
        history.append((len(tr), int(timeline.target_time_unix[tr, -1].max())))
    point = np.mean(np.stack(fits, axis=0), axis=0)
    if not np.isfinite(point).all():
        raise ValueError("Non-finite weekly LEAR forecasts")
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("wb") as f:
        np.savez_compressed(f, signature=signature, rows=block, point=point,
                            transforms=transformations, history=history)
    tmp.replace(path)
    print(f"{cache.parent.name} {datetime.fromtimestamp(start, AEST).date()} saved", flush=True)
    return path


def score_weeks(timeline, evaluation, paths, out):
    import numpy as np
    from forecasting.aligned_scoring import QUANTILE_LEVELS, make_prediction_artifact, score_predictions
    from forecasting.common.calibration import absolute_residual_cp
    from forecasting.datasets import PriceTransform

    # Same trailing residual mask and shortest-window transform as run_rolling_lear.
    pred = np.full_like(timeline.actual, np.nan, dtype=np.float64)
    quantiles, seen, details = [], [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            rows, point = data["rows"], data["point"]
            location, scale = data["transforms"][0]
            anchor = PriceTransform("asinh", float(location), float(scale))
            time0 = int(timeline.origin_unix[rows[0]])
            detail = dict(start_unix=time0, history_rows_and_last_target=data["history"].tolist(),
                          location_scale=data["transforms"].tolist(), origins=len(rows))
        if time0 >= START:
            cal = np.flatnonzero((timeline.origin_unix >= time0 - CP_DAYS * DAY) &
                                 (timeline.target_time_unix[:, -1] <= time0 - 3600))
            if len(cal) < 12 or not np.isfinite(pred[cal]).all():
                raise ValueError("Missing out-of-sample predictions for CP")
            q = absolute_residual_cp(anchor.forward(point), anchor.forward(pred[cal]),
                                     anchor.forward(timeline.actual[cal]), QUANTILE_LEVELS)
            quantiles.append(anchor.inverse(np.clip(q, -12., 12.)))
            detail["cp_rows"] = len(cal)
            seen.append(rows)
        pred[rows] = point
        details.append(detail)
    idx = np.concatenate(seen)
    if (not np.array_equal(timeline.origin_unix[idx], evaluation.origin_unix)
            or not np.array_equal(timeline.actual[idx], evaluation.actual)):
        raise ValueError("2021 scoring coordinates do not match the original fold")
    arrays = dict(point=pred[idx], quantiles=np.sort(np.concatenate(quantiles), axis=-1),
                  actual=evaluation.actual, origin_unix=evaluation.origin_unix,
                  target_time_unix=evaluation.target_time_unix, quantile_levels=QUANTILE_LEVELS)
    artifact = make_prediction_artifact(
        **arrays, metadata=dict(evaluation.metadata, source="rolling_lear_cp", seed=2026,
                                output_type="quantile", prediction_space="raw_rrp"))
    score = score_predictions(artifact)
    metrics = dict(qs=score["quantile_score_proxy"], mae=score["mae"], rmse=score["rmse_pooled"],
                   cov80=score["coverage_80"], cov90=score["coverage_90"],
                   width80=score["interval_width_80"], width90=score["interval_width_90"])
    np.savez_compressed(out / "forecasts.npz", **arrays)
    return {k: float(v) for k, v in metrics.items()}, details


def run_region(repo, out, region, block_workers, protocol):
    import joblib

    start = time.monotonic()
    folder = out / region
    cache = folder / "weeks"
    cache.mkdir(parents=True, exist_ok=True)
    timeline, evaluation, hashes = build_fold(repo, region)
    signature = hashlib.sha256(json.dumps([protocol, hashes], sort_keys=True).encode()).hexdigest()
    end = int(evaluation.origin_unix[-1]) + 1
    weeks = range(START - CP_DAYS * DAY, end, 7 * DAY)
    paths = joblib.Parallel(n_jobs=block_workers, backend="loky", temp_folder=str(folder),
                            max_nbytes="1M", mmap_mode="r", batch_size=1)(
        joblib.delayed(fit_week)(timeline, t, min(t + 7 * DAY, end), cache, signature) for t in weeks)
    metrics, details = score_weeks(timeline, evaluation, paths, folder)
    report = dict(region=region, metrics=metrics, hashes=hashes, signature=signature,
                  n_origins=len(evaluation), weeks=details, seconds=time.monotonic() - start)
    write_json(folder / "result.json", report)
    print(region, metrics, flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT, help="Directory containing data/")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--regions", nargs="+", choices=REGIONS, default=list(REGIONS))
    p.add_argument("--workers", type=int, default=3, help="Concurrent regions")
    p.add_argument("--block-workers", type=int, default=1, help="Concurrent weeks per region")
    args = p.parse_args()
    if min(args.workers, args.block_workers) < 1 or len(set(args.regions)) != len(args.regions):
        p.error("Positive worker counts and distinct regions required")
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      NUMEXPR_NUM_THREADS="1", BLIS_NUM_THREADS="1")
    from importlib.metadata import version

    out, repo = args.out.resolve(), args.repo.resolve()
    if "test" in out.parts or "fair_hpo_v3_test" in out.parts:
        p.error("Choose a separate historical output directory")
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__).resolve(), CONFIG, *sorted((ROOT / "forecasting").rglob("*.py"))]
    protocol = dict(bounds=BOUNDS, window_days=list(WINDOWS), refit_days=7, cp_days=CP_DAYS,
                    region_set=args.regions, max_iter=5000, tol=1e-4, python=platform.python_version(),
                    versions={n: version(n) for n in ("numpy", "scipy", "pandas", "scikit-learn", "joblib")},
                    source_sha256={str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest()
                                   for f in sources})
    run = out / "run.json"
    if run.exists():
        if json.loads(run.read_text())["protocol"] != protocol:
            p.error("Existing output belongs to another protocol. Use a fresh directory.")
    elif any(out.iterdir()):
        p.error("Choose an empty directory for a new run")
    else:
        write_json(run, dict(protocol=protocol, git_head=git("rev-parse", "HEAD"),
                             branch=git("branch", "--show-current"), workers=args.workers,
                             block_workers=args.block_workers))
    with ProcessPoolExecutor(max_workers=min(args.workers, len(args.regions)),
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = {r: pool.submit(run_region, repo, out, r, args.block_workers, protocol)
                for r in args.regions}
        results = {r: job.result()["metrics"] for r, job in jobs.items()}
    macro = {k: sum(row[k] for row in results.values()) / len(results)
             for k in results[args.regions[0]]}
    write_json(out / "summary.json", dict(fold="2021", per_region=results, macro=macro,
                                          all_three_regions=set(results) == set(REGIONS)))
    print("2021 equal-region average", macro, flush=True)


if __name__ == "__main__":
    main()
