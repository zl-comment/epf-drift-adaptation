"""Re-evaluate Appendix D using frozen hourly forecasts. No model fitting.

python scripts/ae_revision/calibration.py --archive /path/to/epf-drift-adaptation-v1 --out results
All methods start without earlier errors. The published numbers below are audit
targets only. They are never passed to the calibration or estimation functions.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CALIBRATOR = ROOT / 'forecasting/drift_adaptation/online_calibrator.py'
REGIONS = ('NSW1', 'QLD1', 'TAS1')
SEEDS = (2026, 2027, 2028)
TAU = np.array([.05, .10, .50, .90, .95])
AEST = timezone(timedelta(hours=10))
FIRST = int(datetime(2023, 1, 1, tzinfo=AEST).timestamp())
N = 17521
BLOCKS = (7, 14)
DRAWS, RNG = 2000, 2026
BASE_COMMIT = '0313d2022592900bbb1c5d30aaeffe49c0d73f2f'
BRANCH = 'research/ae-v2-server93-20261216'
# Source: epf-drift-adaptation-v1/manifest_sha256.json
EXPECTED = {
    'NSW1': 'bece79ee707391a3ead8176802941980deb6fd9b89e8b3950d1b7efe52d3372a',
    'QLD1': '3d4e465e27d0cbc9e48dc03c819ca884bf5786353e7f3aa2e8c7571faebac67e',
    'TAS1': 'a06151dfbc93f8c309f241295773ce48932b8a3665445bf4e8dcd02e46f98415',
}
MODELS = {
    10: 'DualTimesField_GlobalZ', 11: 'DLinear_R3', 12: 'PatchTST_R3',
    13: 'DualTimesField_R3', 24: 'Route1_RollLGBM', 25: 'Route1_RollLGBM+LS-ACI',
    26: 'Unified_Full_NoACI', 27: 'Unified_DLinear+LS-ACI',
    28: 'Unified_Full+LS-ACI', 29: 'Unified_PatchTST+LS-ACI',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def inputs(archive):
    paths = {}
    for folder in (archive, archive / 'predictions_2023_2024',
                   archive / 'epf-drift-adaptation-v1/predictions_2023_2024'):
        paths = {r: folder / f'{r}_test_predictions.npz' for r in REGIONS}
        if all(p.is_file() for p in paths.values()):
            break
    for r, p in paths.items():
        if digest(p) != EXPECTED[r]:
            raise ValueError(f'Archive SHA-256 mismatch for {p}')
    return paths


def provenance(*files):
    def git(*args):
        try:
            return subprocess.check_output(['git', '-C', str(ROOT), *args],
                                           stderr=subprocess.DEVNULL, text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return dict(base_commit=BASE_COMMIT, protocol_branch=BRANCH,
                checkout_commit=git('rev-parse', 'HEAD'), checkout_branch=git('branch', '--show-current'),
                sources_sha256={p.name: digest(p) for p in files}, archive_sha256=EXPECTED,
                numpy=np.__version__, python=sys.version.split()[0], regions=REGIONS, seeds=SEEDS,
                bootstrap=dict(block_days=BLOCKS, draws=DRAWS, seed=RNG,
                               design='paired non-overlapping calendar blocks including short final block, '
                                      'same draws for all regions, seeds and methods, pointwise percentile 95%'))


def read_timeline(z):
    origins, y = z['origin_unix'], z['actual'].astype(float)
    np.testing.assert_array_equal(origins, FIRST + np.arange(N) * 3600)
    np.testing.assert_array_equal(z['target_time_unix'], origins[:, None] + np.arange(24) * 3600)
    np.testing.assert_allclose(z['quantile_levels'], TAU)
    if y.shape != (N, 24) or not np.isfinite(y).all():
        raise ValueError('Invalid observed prices')
    np.testing.assert_allclose(y[:-1, 1:], y[1:, :-1], rtol=0, atol=1e-6)
    return origins, y


def forecast(z, model_id, seed):
    name = f'{MODELS[model_id]}__seed{seed}'
    q = z[name].astype(float)
    if q.shape != (N, 24, 5) or not np.isfinite(q).all() or (np.diff(q, axis=-1) < 0).any():
        raise ValueError(f'Invalid archived forecasts for {name}')
    return q


def resample(n, length):
    starts = np.arange(0, n, length)
    sizes = np.diff(np.r_[starts, n])
    draws = np.random.default_rng(RNG).integers(0, len(starts), (DRAWS, len(starts)))
    weights = np.stack([np.bincount(row, minlength=len(starts)) for row in draws])
    return starts, weights, weights @ sizes


def interval(point, samples):
    low, high = np.percentile(samples, (2.5, 97.5))
    return dict(estimate=float(point), low95=float(low), high95=float(high))


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n', encoding='utf-8')


# A blend name refers to the neural constituent. The tree weight is 0.5.
BASES = ('tree', 'DLinear', 'PatchTST', 'DualTimesField',
         'blend_DualTimesField', 'blend_DLinear', 'blend_PatchTST')
RULES = ('raw', 'LS-CQR', 'Sym-ACI', 'LS-ACI', 'location_floor')
METRICS = ('qs', 'mae', 'cov80_pct', 'cov90_pct', 'width80', 'width90',
           'miss_low80_pct', 'miss_high80_pct', 'miss_low90_pct', 'miss_high90_pct')
COMMON = dict(w_loc=28, beta_loc=1., c_loc=40., s_min=2., kappa_bounds=(.65, 2.2))
ACI = dict(eta=.03, rho=.001)
CQR = dict(w_scale=56, lambda_scale=.65, scale_stride_hours=6, min_scale_origins=48)

# Printed precision in paper/applied_energy_v2/tables/cold.tex at BASE_COMMIT.
# Row order is BASES[:5] x RULES[:4]. QS SD uses divisor three.
CONTROLS = (
    (23.02, .01, 34.54, 69.3, 83.7, 73.6, 125.7),
    (22.96, .01, 34.51, 76.7, 88.0, 90.2, 147.8),
    (23.09, .01, 34.51, 79.1, 89.3, 97.0, 154.8),
    (23.01, .01, 34.51, 78.3, 88.9, 96.4, 153.5),
    (25.85, .23, 37.40, 82.1, 90.0, 130.0, 186.7),
    (25.10, .09, 37.12, 81.4, 90.4, 113.4, 167.0),
    (25.19, .13, 37.12, 81.3, 90.5, 118.3, 176.1),
    (25.09, .10, 37.12, 81.5, 90.5, 114.3, 167.6),
    (25.99, .30, 38.85, 80.1, 90.0, 120.7, 174.5),
    (25.51, .12, 38.41, 80.5, 90.3, 116.0, 167.6),
    (25.57, .15, 38.41, 80.3, 90.2, 117.1, 169.0),
    (25.52, .11, 38.41, 80.5, 90.3, 116.8, 169.0),
    (26.11, .08, 38.75, 84.8, 93.2, 124.7, 185.5),
    (25.53, .02, 38.49, 82.4, 91.6, 110.2, 160.6),
    (25.44, .04, 38.49, 81.6, 91.1, 108.9, 159.8),
    (25.48, .03, 38.49, 82.0, 91.4, 110.3, 160.6),
    (23.43, .04, 35.24, 83.5, 93.1, 99.2, 155.6),
    (23.21, .01, 35.17, 81.6, 91.4, 91.8, 138.4),
    (23.16, .02, 35.17, 80.9, 90.8, 91.2, 137.5),
    (23.20, .01, 35.17, 81.2, 91.1, 92.6, 138.8),
)


def symmetric(location, y, origins):
    """Sym-ACI reconstruction. Share a multiplier, retaining unequal initial distances."""
    out = np.empty_like(location)
    center = location[..., 2]
    delta = location - center[..., None]
    log_bounds = np.log(COMMON['kappa_bounds'])
    ell = np.zeros(2)  # 90% then 80%
    targets = np.array([.10, .20])
    j = 0
    for t, issue in enumerate(origins):
        while j < t and origins[j] + 86400 <= issue:
            outside = ((y[j, :, None] < out[j, :, :2]) |
                       (y[j, :, None] > out[j, :, 4:2:-1]))
            ell = np.clip((1 - ACI['rho']) * ell + ACI['eta'] * (outside.mean(0) - targets),
                          *log_bounds)
            j += 1
        k90, k80 = np.exp(ell)
        row = center[t, :, None] + delta[t] * [k90, k80, 1., k80, k90]
        row[:, 0] = np.minimum(row[:, 0], row[:, 1])
        row[:, 4] = np.maximum(row[:, 3], row[:, 4])
        out[t] = row
    return out


def scores(q, y):
    if not np.isfinite(q).all() or (np.diff(q, axis=-1) < 0).any():
        raise ValueError('Invalid calibrated quantiles')
    err = y[..., None] - q
    qs = 2 * np.maximum(TAU * err, (TAU - 1) * err).mean((1, 2))
    misses = [100 * x.mean(1) for x in
              (y < q[..., 1], y > q[..., 3], y < q[..., 0], y > q[..., 4])]
    return np.column_stack((qs, np.abs(err[..., 2]).mean(1), 100 - misses[0] - misses[1],
                            100 - misses[2] - misses[3], (q[..., 3] - q[..., 1]).mean(1),
                            (q[..., 4] - q[..., 0]).mean(1), *misses))


def calibrated(q, y, origins):
    # Import only the NumPy implementation. The package initializer loads training libraries.
    if str(CALIBRATOR.parent) not in sys.path:
        sys.path.insert(0, str(CALIBRATOR.parent))
    import online_calibrator as cal
    if Path(cal.__file__).resolve() != CALIBRATOR or cal.MATURITY_LAG_SECONDS != 86400:
        raise RuntimeError('Unexpected calibration implementation')
    cqr, diag = cal.calibrate_trajectory_ls_cqr(q, y, origins, **COMMON, **CQR)
    aci, aux = cal.calibrate_trajectory_ls_aci(q, y, origins, **COMMON, **ACI)
    np.testing.assert_array_equal(diag['loc_shift'], aux['loc_shift'])
    # Unit multipliers preserve the same 2 AUD/MWh distance floor in the control.
    center = aci[..., 2:3]
    loc = q.copy()
    loc[..., 2:3] = center
    loc[..., :2] = center - np.maximum(q[..., 2:3] - q[..., :2], COMMON['s_min'])
    loc[..., 3:] = center + np.maximum(q[..., 3:] - q[..., 2:3], COMMON['s_min'])
    sym = symmetric(loc, y, origins)
    for pred in (aci, sym, cqr):
        np.testing.assert_array_equal(pred[..., 2], loc[..., 2])
        np.testing.assert_allclose(pred[:24], loc[:24], rtol=0, atol=1e-10)
    return q, cqr, sym, aci, loc


def evaluate(job):
    region, seed, path = job
    starts = np.arange(0, N, 7 * 24)
    totals = np.empty((len(starts), len(BASES), len(RULES), len(METRICS)))
    with np.load(path, allow_pickle=False) as z:
        origins, y = read_timeline(z)
        tree = forecast(z, 24, seed)
        for b, mid in enumerate((24, 11, 12, 13, 26, 11, 12)):
            q = tree if mid == 24 else forecast(z, mid, seed)
            if b >= 5:
                q = (q + tree) * .5
            elif mid == 26:
                # The historical blend was computed before float32 archival.
                np.testing.assert_allclose(q, .5 * (forecast(z, 13, seed) + tree),
                                           rtol=2e-7, atol=1e-4)
            for k, pred in enumerate(calibrated(q, y, origins)):
                totals[:, b, k] = np.add.reduceat(scores(pred, y), starts, axis=0)
            print(f'{region} {seed} {BASES[b]} done', flush=True)
    return totals


def summarize(totals, out):
    # Shape: regions x seeds x calendar blocks x bases x calibrators x metrics.
    by_run = totals.sum(axis=2) / N
    by_seed = by_run.mean(axis=0)
    point = by_seed.mean(axis=0)
    rows, runs, checks = [], [], []
    for b, base in enumerate(BASES):
        for k, rule in enumerate(RULES):
            historical = b < 5 and k < 4
            key = dict(base=base, rule=rule, group='Table_D' if historical else 'extension')
            row = dict(**key, **dict(zip(METRICS, point[b, k])),
                       qs_sd_population=by_seed[:, b, k, 0].std(),
                       qs_sd_sample=by_seed[:, b, k, 0].std(ddof=1))
            rows.append(row)
            for ri, r in enumerate(REGIONS):
                for si, s in enumerate(SEEDS):
                    runs.append(dict(**key, region=r, seed=s,
                                     **dict(zip(METRICS, by_run[ri, si, b, k]))))
            if historical:
                fields = ('qs', 'qs_sd_population', *METRICS[1:6])
                for i, (field, printed) in enumerate(zip(fields, CONTROLS[4 * b + k])):
                    value = float(row[field])
                    checks.append(dict(**key, metric=field, printed=printed, calculated=value,
                                       matches=round(value, 2 if i < 3 else 1) == printed))
    write_csv(out / 'calibration_summary.csv', rows)
    write_csv(out / 'calibration_runs.csv', runs)
    write_csv(out / 'calibration_table_D_check.csv', checks)
    # The panel is balanced. Averaging region and seed block sums first is exact.
    weekly = totals.mean(axis=(0, 1))
    pairs = []
    for days in BLOCKS:
        starts, weights, counts = resample(N, days * 24)
        sums = np.add.reduceat(weekly, starts // 168, axis=0)
        boot = np.tensordot(weights, sums, axes=1) / counts[:, None, None, None]
        for b, base in enumerate(BASES):
            for cand, ref in ((3, 2), (3, 1), (3, 0), (3, 4), (2, 4), (4, 0)):
                for j, metric in enumerate(METRICS):
                    estimate = point[b, cand, j] - point[b, ref, j]
                    draws = boot[:, b, cand, j] - boot[:, b, ref, j]
                    pairs.append(dict(base=base, candidate=RULES[cand], reference=RULES[ref],
                                      metric=metric, block_days=days, **interval(estimate, draws)))
    write_csv(out / 'calibration_paired.csv', pairs)
    np.savez_compressed(out / 'calibration_weekly.npz', sums=totals, regions=REGIONS, seeds=SEEDS,
                        metrics=METRICS, bases=BASES, rules=RULES, origin_start=FIRST,
                        origin_count=np.diff(np.r_[np.arange(0, N, 168), N]))
    return [row for row in checks if not row['matches']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=3, choices=range(1, 10))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths = inputs(args.archive)
    jobs = [(r, s, paths[r]) for r in REGIONS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        totals = np.stack(list(pool.map(evaluate, jobs)))
    mismatches = summarize(totals.reshape(len(REGIONS), len(SEEDS), *totals.shape[1:]), args.out)
    report = dict(**provenance(Path(__file__).resolve(), CALIBRATOR), origins=N, leads=24,
                  workers=args.workers, parameters=dict(common=COMMON, aci=ACI, cqr=CQR),
                  initialization='cold start 2023-01-01 00:00 AEST, complete origins after 24 hours',
                  symmetric='reconstructed shared log multiplier per interval, total misses minus target',
                  extensions='location_floor uses unit multipliers. DLinear and PatchTST blends '
                             'use equal weights on archived uncalibrated forecasts.',
                  table_D_cells=140, mismatches=mismatches)
    write_json(args.out / 'calibration_audit.json', report)
    print(f'Appendix D: {140-len(mismatches)}/140 cells match at printed precision', flush=True)


if __name__ == '__main__':
    main()
