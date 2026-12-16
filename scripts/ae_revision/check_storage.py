"""Independent AEST, accounting and forward optimality check of storage.py outputs.

No imports from the scheduler. The CSVs are the source of hourly prices.
The original forecast dataset stores price labels in single precision
(forecasting/datasets.py). Verify that conversion and also price the schedules
and optimise the oracle at the full precision of the hourly source CSVs.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

NAMES = {
    10: 'DualTimesField_GlobalZ', 11: 'DLinear_R3', 24: 'Route1_RollLGBM',
    25: 'Route1_RollLGBM+LS-ACI', 27: 'Unified_DLinear+LS-ACI',
    28: 'Unified_Full+LS-ACI', 29: 'Unified_PatchTST+LS-ACI',
}
CSV_HASH = {
    'NSW1': '454ac6013d13f351c6c1edf5dde832b66a441639a9f35414c8de0d23a8c8c08f',
    'QLD1': '29bfc9d1c02fc78baac77d145d3313132174559f4a3acc05ba7b42f1317d400f',
    'TAS1': '260df3603a382c1173566b089913b82586cb28d09a0efa17e289b91029178045',
}
START = datetime.fromisoformat('2023-01-01T00:00:00+10:00')
END = datetime.fromisoformat('2025-01-01T00:00:00+10:00')
DAYS = (END - START).days
HOUR = timedelta(hours=1)
TOL = 1e-7


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_hours(path, region):
    hours, values = [], []
    t = START
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] != 'test':
                continue
            require(row['region'] == region and row['delivery_start_aest'] == t.isoformat()
                    and row['available_at_aest'] == (t + HOUR).isoformat()
                    and int(row['source_interval_minutes']) == 5
                    and int(row['source_interval_count']) == 12, f'{region} timestamp or source at {t}')
            hours.append(int(t.timestamp()))
            values.append(float(row['rrp_aud_per_mwh']))
            t += HOUR
    require(t == END and np.isfinite(values).all(), f'{region} incomplete prices')
    return np.asarray(hours), np.asarray(values).reshape(DAYS, 24)


def forward(buy, sell):
    """Bellman recursion over ending energy. Each state represents 0.5 MWh.

    For state j after an hour, predecessor i may be up to 18 steps lower
    (10 * .92 / .5) or 21 steps higher (10 / .92 / .5). Factoring the
    linear cash flow gives two one-dimensional sliding maxima. No
    transition matrix, path or action supplied by storage.py enters this DP.
    """
    value = np.full((33, DAYS), -np.inf)
    value[16] = 0.
    delta = .5 * np.arange(33)[:, None]
    low = np.full((18, DAYS), -np.inf)
    high = np.full((21, DAYS), -np.inf)
    windows = np.lib.stride_tricks.sliding_window_view
    for h in range(24):
        charge_cost = delta * (buy[:, h] / .92)
        discharge_value = delta * ((sell[:, h] - 5.) * .92)
        up = np.vstack((low, value + charge_cost))
        down = np.vstack((value + discharge_value, high))
        value = np.maximum(windows(up, 19, axis=0).max(-1) - charge_cost,
                           windows(down, 22, axis=0).max(-1) - discharge_value)
    return value[16]


def schedule(path):
    require(np.all((path >= 0) & (path <= 32)) and np.all(path[:, [0, -1]] == 16),
            'Grid or boundary violation')
    e = 2. + path.astype(float) * .5
    change = e[:, 1:] - e[:, :-1]
    imports = np.where(change > 0, change / .92, 0.)
    exports = np.where(change < 0, -change * .92, 0.)
    require(imports.max() <= 10 and exports.max() <= 10, 'Grid power limit')
    reconstructed = 10. + np.cumsum(imports * .92 - exports / .92, axis=1)
    np.testing.assert_allclose(reconstructed, e[:, 1:], rtol=0, atol=1e-10)
    return imports, exports


def annual(net):
    return float(net.sum() * 365 / (net.size * 1000))


def verify(args):
    root = args.results
    audit = json.loads((root / 'storage_audit.json').read_text())
    files = {p.name: sha(p) for p in (Path(__file__), root / 'storage_dispatch.npz',
             root / 'storage_daily.csv', root / 'storage_summary.csv', root / 'storage_audit.json')}
    with np.load(root / 'storage_dispatch.npz', allow_pickle=False) as d:
        regions, seeds, labels = (d[name].tolist() for name in ('regions', 'seeds', 'scenarios'))
        origin, paths, net = d['origin_unix'], d['state_index'], d['net_AUD']
        np.testing.assert_array_equal(d['energy_grid_MWh'], np.linspace(2., 18., 33))
    require(regions == list(CSV_HASH) and seeds == [2026, 2027, 2028], 'Regions or seeds')
    require(labels == ['oracle'] + [f'{m}@{r}' for m in NAMES for r in ('0', '0.25')], 'Scenarios')
    require(paths.shape == (3, 3, 15, DAYS, 25) and paths.dtype.kind in 'ui'
            and net.shape == paths.shape[:-1] and np.isfinite(net).all(), 'Dispatch array shape')
    raw_net = np.empty_like(net)
    ledger = {}
    checks = {}
    for ri, reg in enumerate(regions):
        source = args.data / 'aemo_nem' / f'{reg.lower()}_hourly.csv'
        archive = args.archive / 'predictions_2023_2024' / f'{reg}_test_predictions.npz'
        if not archive.exists():
            archive = args.archive / archive.name
        files[source.name], files[archive.name] = sha(source), sha(archive)
        require(files[source.name] == CSV_HASH[reg] and files[archive.name] == audit['archive_sha256'][reg],
                f'{reg} input hash')
        hours, prices = read_hours(source, reg)
        np.testing.assert_array_equal(hours.reshape(-1, 24)[:, 0], origin)
        rounded = prices.astype('float32').astype(float)
        windows = np.lib.stride_tricks.sliding_window_view
        optimum = forward(rounded, rounded)
        exact_optimum = forward(prices, prices)
        np.testing.assert_allclose(net[ri, :, 0], np.tile(optimum, (3, 1)), atol=TOL, rtol=0)
        max_gap, max_cash = 0., 0.
        with np.load(archive, allow_pickle=False) as z:
            np.testing.assert_array_equal(z['origin_unix'], hours[:-23])
            np.testing.assert_array_equal(z['target_time_unix'], windows(hours, 24))
            np.testing.assert_array_equal(z['actual'], windows(rounded.ravel(), 24))
            np.testing.assert_allclose(z['quantile_levels'], [.05, .10, .50, .90, .95])
            for si, seed in enumerate(seeds):
                for mi, label in enumerate(labels):
                    imports, exports = schedule(paths[ri, si, mi])
                    flow = exports - imports
                    cost = 5. * exports.sum(1)
                    cash = (rounded * flow).sum(1) - cost
                    raw_net[ri, si, mi] = (prices * flow).sum(1) - cost
                    max_cash = max(max_cash, float(np.max(np.abs(net[ri, si, mi] - cash))))
                    require(max_cash < TOL and np.all(cash <= optimum + TOL), f'{reg} cash {label}')
                    if mi:
                        model, rate = label.split('@')
                        if rate == '0':
                            q = z[f'{NAMES[int(model)]}__seed{seed}'][::24].astype(float)
                        risk = float(rate)
                        sell = (1. - risk) * q[..., 2] + risk * q[..., 1]
                        buy = (1. - risk) * q[..., 2] + risk * q[..., 3]
                        planned = (sell * exports - buy * imports).sum(1) - cost
                        gap = float(np.max(np.abs(planned - forward(buy, sell))))
                        require(gap < TOL, f'{reg} {seed} {label} optimality gap {gap}')
                        max_gap = max(max_gap, gap)
                    elif si:
                        np.testing.assert_array_equal(paths[ri, si, mi], paths[ri, 0, mi])
                        continue
                    ledger[(reg, str(seed) if mi else '', label)] = np.column_stack(
                        (imports.sum(1), exports.sum(1), cash))
        checks[reg] = dict(csv_hours=int(hours.size), matched_labels=int((hours.size - 23) * 24),
                           max_price_rounding_AUD_MWh=float(np.max(np.abs(rounded - prices))),
                           oracle_max_gap_AUD=float(np.max(np.abs(net[ri, 0, 0] - optimum))),
                           strategy_max_gap_AUD=max_gap, cash_max_gap_AUD=max_cash,
                           oracle_annual_kAUD=annual(optimum), csv_oracle_annual_kAUD=annual(exact_optimum),
                           oracle_2023_total_kAUD=float(optimum[:365].sum() / 1000),
                           oracle_2024_total_kAUD=float(optimum[365:].sum() / 1000))
        print(reg, checks[reg], flush=True)

    seen = {key: np.zeros(DAYS, dtype=bool) for key in ledger}
    days = {(START + timedelta(days=i)).date().isoformat(): i for i in range(DAYS)}
    with (root / 'storage_daily.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            key = (row['region'], row['seed'], row['scenario'])
            day = days[row['date_AEST']]
            require(not seen[key][day] and int(row['issue_unix']) == origin[day], 'Duplicate or mistimed day')
            seen[key][day] = True
            for j, field in enumerate(('grid_charge_MWh', 'grid_discharge_MWh', 'net_AUD')):
                require(abs(float(row[field]) - ledger[key][day, j]) < TOL, f'Daily mismatch {key} {field}')
    require(all(mask.all() for mask in seen.values()), 'Incomplete daily cash ledger')
    table = {}
    with (root / 'storage_summary.csv').open(newline='') as f:
        for row in csv.DictReader(f):
            label = row['scenario']
            mi = labels.index(label)
            panel = net[:, :, mi]
            revenue = annual(panel)
            metrics = [revenue, 100 * revenue / annual(net[:, :, 0]),
                       float(np.sort(panel, axis=-1)[..., :37].mean()), float(100 * (panel < 0).mean())]
            columns = ('annual_kAUD', 'capture_pct', 'tail_AUD', 'loss_days_pct')
            np.testing.assert_allclose(metrics, [float(row[k]) for k in columns], rtol=0, atol=TOL)
            table[label] = dict(annual_kAUD=revenue, same_path_at_csv_precision_kAUD=annual(raw_net[:, :, mi]))
    require(list(table) == labels, 'Incomplete summary')
    return dict(status='passed', sources_sha256=files, protocol_branch=audit['protocol_branch'],
                base_commit=audit['base_commit'], numpy=np.__version__, start=START.isoformat(),
                end_exclusive=END.isoformat(), days=DAYS, daily_cash_rows=DAYS * len(ledger),
                method='CSV timestamps and hourly RRP, exact float32 labels, forward Bellman '
                       'values for all 15 scenarios, independent energy and cash accounting',
                regions=checks, annual=table, tolerance_AUD=TOL,
                csv_oracle_macro_kAUD=float(np.mean([c['csv_oracle_annual_kAUD'] for c in checks.values()])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'data', 'results'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args)
    (args.results / 'storage_check.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Verified', report['daily_cash_rows'], 'daily records. Oracle at full CSV precision, kAUD:',
          report['csv_oracle_macro_kAUD'])


if __name__ == '__main__':
    main()
