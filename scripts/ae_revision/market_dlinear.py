"""Price-only DLinear transfer diagnostic. No Australian observations or tuning.

python scripts/ae_revision/market_dlinear.py --data ../markets --out ../out/dlinear

Issue one 24-hour forecast after observing the previous 72 hourly prices.
Daily origins on the published 24-slot grid are a statistical simulation,
not the historical bidding deadlines or a replication of the full NEM model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

import calibration as ua
import markets
from forecasting.aligned_inputs import AlignedSplit
from forecasting.drift_adaptation.robust_anchor_norm import fit_neural_route3

N, STOP, LAGS = markets.N, 56, 3
FIT_END = N - STOP
SEEDS = (2026, 2027, 2028)
CONFIG = {"model_baselines": {"dlinear": {"kernel": 25, "adapter": False}}}
TRAIN = dict(epochs=100, patience=15, batch_size=256, learning_rate=.001,
             weight_decay=.0001, lr_scheduler="cosine", device="cpu")
LOCAL = dict(gamma_pd=0., tau_price=4., tau_exog=3.5, c_pd=8., sigma_floor=10., beta_sigma=0.)
ACI = {**ua.COMMON, **ua.ACI}
DRAWS, RNG = 20000, 2026
COMPARISONS = (
    ("local_raw", "global_raw"),
    ("local_LS-ACI", "global_LS-ACI"),
    ("global_LS-ACI", "global_raw"),
    ("local_LS-ACI", "local_raw"),
    ("local_LS-ACI", "global_raw"),
)


def load_prices(path, market):
    if ua.digest(path) != markets.FILES[market]:
        raise ValueError(f"Unexpected epftoolbox revision for {market}")
    # The other columns include released model forecasts. Discard them entirely.
    df = pd.read_csv(path, index_col=0, parse_dates=[0])[["Real price"]]
    expected = pd.date_range(df.index[0].normalize(), periods=2*N*24, freq="h")
    y = df["Real price"].to_numpy(dtype=np.float64)
    if not df.index.equals(expected) or not np.isfinite(y).all():
        raise ValueError(f"Unexpected time grid or prices for {market}")
    dates = df.index[::24]
    origins = dates.to_numpy(dtype="datetime64[s]").astype(np.int64)
    np.testing.assert_array_equal(np.diff(origins), np.full(2*N - 1, 86400))
    return y.reshape(2*N, 24), origins, dates


def history(y, days):
    # d-3, d-2 and d-1 only. Each row predicts every hour of day d.
    return y[days[:, None] + np.arange(-LAGS, 0)].reshape(len(days), LAGS * 24)


def make_split(y, dates, days, mu, sd, role, market):
    n = len(days)
    x = history(y, days)
    # Empty blocks preserve the common training interface without supplying
    # calendar, predispatch, demand, or other covariates. The adapter is off.
    inputs = dict(history_values=((x - mu) / sd).astype(np.float32)[..., None],
                  history_calendar=np.empty((n, LAGS*24, 0), dtype=np.float32),
                  origin_context=np.empty((n, 0), dtype=np.float32))
    for k in ("future_calendar", "future_exogenous", "ctf_exogenous", "quantile_exogenous"):
        inputs[k] = np.empty((n, 24, 0), dtype=np.float32)
    # The trainer receives no evaluation labels. Only predictions and observed
    # histories are needed until causal calibration and final scoring.
    if role == "external_evaluation":
        actual = np.zeros((n, 24), dtype=np.float64)
        target = np.zeros((n, 24), dtype=np.float32)
    else:
        actual = y[days]
        target = ((actual - mu) / sd).astype(np.float32)
    return AlignedSplit(
        inputs=inputs, actual=actual, target=target, origin_unix=dates[days],
        target_time_unix=dates[days, None] + np.arange(24) * 3600,
        metadata=dict(split=role, region=market, price_transform="identity",
                      target_mean=mu, target_std=sd, standardization="train_zscore"))


def paired_draws():
    # N=364 gives exactly 52 or 26 complete non-overlapping calendar blocks.
    weights = {}
    for length in (7, 14):
        count = N // length
        if count * length != N:
            raise ValueError("Incomplete block")
        ids = np.random.default_rng(RNG).integers(count, size=(DRAWS, count))
        row = np.repeat(np.arange(DRAWS), count)
        weights[length] = np.bincount(row * count + ids.ravel(),
                                      minlength=DRAWS*count).reshape(DRAWS, count) / count
    return weights


def contrasts(market, paths, weights):
    # Average losses, not quantile predictions, across seeds before blocking.
    # All methods use the same resampled calendar indices within a market.
    rows = []
    for candidate, reference in COMPARISONS:
        diff = paths[candidate] - paths[reference]
        row = dict(market=market, candidate=candidate, reference=reference)
        for metric, value in zip(ua.METRICS, diff.mean(axis=0)):
            row[f"delta_{metric}"] = float(value)
        for length, counts in weights.items():
            block = diff.reshape(N // length, length, len(ua.METRICS)).mean(axis=1)
            low, high = np.percentile(counts @ block, [2.5, 97.5], axis=0)
            for j, metric in enumerate(ua.METRICS):
                suffix = "" if metric == "qs" else "_" + metric
                row[f"lo{length}{suffix}"] = float(low[j])
                row[f"hi{length}{suffix}"] = float(high[j])
        rows.append(row)
    return rows


def evaluate(market, args, weights):
    y, origins, dates = load_prices(args.data / (market + ".csv"), market)
    mu, sd = float(y[:FIT_END].mean()), float(y[:FIT_END].std())
    if not sd > 0.:
        raise ValueError(f"Zero training dispersion for {market}")
    train, stop, evaluation = [
        make_split(y, origins, np.arange(start, end), mu, sd, role, market)
        for role, start, end in [("train", LAGS, FIT_END), ("early_stop", FIT_END, N),
                                 ("external_evaluation", N, 2*N)]]
    if (train.target_time_unix.max() >= stop.origin_unix.min()
            or stop.target_time_unix.max() >= evaluation.origin_unix.min()):
        raise ValueError("Overlapping train, stopping or evaluation targets")
    truth, issue = y[N:], evaluation.origin_unix
    cut = N // 2
    changed = y.copy()
    changed[N+cut:] += 5000.
    days = np.arange(N, N+cut+1)
    np.testing.assert_array_equal(history(changed, days), history(y, days))
    arrays = dict(actual=truth, origin_unix=issue, target_time_unix=evaluation.target_time_unix,
                  quantile_levels=ua.TAU)
    settings = dict(training_mean=mu, training_std=sd, start=str(dates[0].date()),
                    last_fit_day=str(dates[FIT_END - 1].date()), stop_start=str(dates[FIT_END].date()),
                    evaluation_start=str(dates[N].date()), evaluation_end=str(dates[-1].date()),
                    fits={})
    scores = {}
    for seed in args.seeds:
        for scale, transform in [("global", None), ("local", LOCAL)]:
            fitted = fit_neural_route3("dlinear", train, stop, evaluation, CONFIG,
                                       seed=seed, route3_params=transform, **TRAIN)
            settings["fits"][f"{scale}_{seed}"] = fitted["metadata"]
            raw = fitted["eval_quantiles"]
            calibrated, _ = markets.calibrate_trajectory_ls_aci(raw, truth, issue, **ACI)
            placebo, _ = markets.calibrate_trajectory_ls_aci(raw, changed[N:], issue, **ACI)
            np.testing.assert_array_equal(calibrated[:cut+1], placebo[:cut+1])
            for rule, q in [("raw", raw), ("LS-ACI", calibrated)]:
                name = f"{scale}_{rule}"
                arrays[f"{name}__seed{seed}"] = q
                scores.setdefault(name, []).append(ua.scores(q, truth))
    pred_file = args.out / f"{market}_predictions.npz"
    np.savez_compressed(pred_file, **arrays)
    settings["predictions_sha256"] = ua.digest(pred_file)
    rows, mean_paths = [], {}
    for name, paths in scores.items():
        mean_paths[name] = np.mean(paths, axis=0)
        by_seed = np.mean(paths, axis=1)
        scale, rule = name.split("_")
        row = dict(market=market, model="DLinear", scale=scale, rule=rule,
                   start=settings["evaluation_start"], end=settings["evaluation_end"],
                   days=N, seeds=len(args.seeds))
        row.update({metric: float(v) for metric, v in zip(ua.METRICS, by_seed.mean(axis=0))})
        row["qs_sd_across_seeds"] = float(by_seed[:, 0].std(ddof=1)) if len(paths) > 1 else None
        rows.append(row)
        print(market, name, "QS", round(row["qs"], 4), "C80", round(row["cov80_pct"], 2), flush=True)
    return rows, contrasts(market, mean_paths, weights), settings


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Repeated seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    targets = ["summary.csv", "paired.csv", "summary.json",
               *[f"{m}_predictions.npz" for m in markets.FILES]]
    if any((args.out / name).exists() for name in targets):
        raise FileExistsError("Choose a new --out directory to preserve the previous run")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    weights = paired_draws()
    scores, paired, info = [], [], {}
    for market in markets.FILES:
        rows, pairs, settings = evaluate(market, args, weights)
        scores.extend(rows)
        paired.extend(pairs)
        info[market] = settings
    for filename, rows in [("summary.csv", scores), ("paired.csv", paired)]:
        with (args.out / filename).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    files = [Path(__file__).resolve(), Path(ua.__file__), Path(markets.__file__), ua.CALIBRATOR]
    files.extend(ROOT / "forecasting" / path for path in (
        "drift_adaptation/robust_anchor_norm.py", "dlinear/model.py", "common/neural.py",
        "aligned_inputs.py", "aligned_scoring.py", "aligned_runner.py", "general_baselines.py",
        "train.py"))
    meta = dict(source=markets.SOURCE, files_sha256=markets.FILES,
                source_sha256={str(f.relative_to(ROOT)): ua.digest(f) for f in files},
                base=ua.BASE_COMMIT, branch=ua.BRANCH, python=sys.version, numpy=np.__version__,
                torch=torch.__version__, pandas=pd.__version__, seeds=args.seeds,
                issue_grid="daily, 24 published slots per day", history_hours=72,
                fit_days=FIT_END, fit_examples=FIT_END-LAGS, stopping_days=STOP, test_days=N,
                config=CONFIG, train=TRAIN, local=LOCAL, calibration=ACI, cold_start=True,
                scope="Separate price-only fits. No predispatch, other exogenous inputs, adapter, "
                      "calendar, tree, blending or local tuning. All price constants use native "
                      "market units. No pooled currency comparisons or operational bidding claims.",
                check="Replacing prices from the midpoint leaves histories and calibrated "
                      "forecasts unchanged through the first perturbed forecast day.",
                bootstrap=dict(draws=DRAWS, seed=RNG, block_days=[7, 14],
                               design="Paired daily score differences averaged over seeds, "
                                      "non-overlapping blocks, pointwise 95% percentile intervals. "
                                      "Conditional on fitted models. Candidate minus reference."),
                markets=info, rows=scores, comparisons=paired)
    (args.out / "summary.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
