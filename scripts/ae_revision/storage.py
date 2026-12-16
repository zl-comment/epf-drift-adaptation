"""Replay Appendix E battery scheduling from archived midnight forecasts.

python scripts/ae_revision/storage.py --archive /path/to/epf-drift-adaptation-v1 --out results
Run adjacent to calibration.py. The historical 730 dates were not specified.
The primary analysis uses every complete day. The 730-day check never selects
a favourable subset: it reports the full range under every single-date deletion.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import calibration as common
else:
    import calibration as common

REGIONS, SEEDS = common.REGIONS, common.SEEDS
MODELS = (10, 11, 24, 25, 27, 28, 29)
SCENARIOS = [(0, None)] + [(m, a) for m in MODELS for a in (0., .25)]
LABELS = ['oracle' if m == 0 else f'{m}@{a:g}' for m, a in SCENARIOS]
METRICS = ('annual_kAUD', 'capture_pct', 'tail_AUD', 'loss_days_pct')
NDAYS = 731
EFF, COST, LIMIT = .92, 5., 10.
GRID = np.arange(2., 18.5, .5)
START = int(np.flatnonzero(GRID == 10.)[0])
DELTA = GRID[None, :] - GRID[:, None]
CHARGE = np.maximum(DELTA, 0) / EFF
DISCHARGE = np.maximum(-DELTA, 0) * EFF
FEASIBLE = (CHARGE <= LIMIT) & (DISCHARGE <= LIMIT)

# Appendix E at BASE_COMMIT. Only the separate comparison uses these rounded values.
LEGACY = {
    'oracle': (1270.9, 100., 462.6, 0.),
    '10@0': (597., 47., -1792.5, 20.3), '10@0.25': (680.6, 53.6, -437.4, 8.2),
    '11@0': (807.7, 63.6, -693.3, 10.5), '11@0.25': (785.9, 61.8, -521.3, 7.8),
    '24@0': (823.6, 64.8, -729.1, 8.7), '24@0.25': (806.7, 63.5, -479.4, 6.1),
    '25@0': (825.6, 65., -645.7, 8.4), '25@0.25': (796.4, 62.7, -453.2, 5.7),
    '27@0': (829.9, 65.3, -588., 8.8), '27@0.25': (812.7, 63.9, -485.3, 6.2),
    '28@0': (819.2, 64.5, -766.4, 9.3), '28@0.25': (814.8, 64.1, -507.7, 5.9),
}


def plan(buy, sell):
    """Independent 24-hour DPs. The only inputs are prices available to the planner."""
    n, hours = buy.shape
    if hours != 24 or buy.shape != sell.shape or (sell > buy).any():
        raise ValueError('Planning price inconsistency')
    # Terminal cost fixes the final energy exactly. Ties favour lower next energy.
    value = np.full((n, len(GRID)), -np.inf)
    value[:, START] = 0.
    policy = np.empty((hours, n, len(GRID)), dtype=np.uint8)
    for h in range(hours - 1, -1, -1):
        candidates = (sell[:, h, None, None] - COST) * DISCHARGE
        candidates -= buy[:, h, None, None] * CHARGE
        candidates += value[:, None, :]
        candidates[:, ~FEASIBLE] = -np.inf
        policy[h] = np.argmax(candidates, axis=-1)
        value = np.take_along_axis(candidates, policy[h, :, :, None], axis=-1)[..., 0]
    path = np.empty((n, hours + 1), dtype=np.uint8)
    path[:, 0] = START
    for h in range(hours):
        path[:, h + 1] = policy[h, np.arange(n), path[:, h]]
    # Rebuild grid-side exchanges independently of the transition tables.
    energy = GRID[path]
    step = np.diff(energy, axis=1)
    charge = np.maximum(step, 0.) / EFF
    discharge = np.maximum(-step, 0.) * EFF
    if (not np.all(energy[:, [0, -1]] == 10.) or energy.min() < 2. or energy.max() > 18.
            or np.any(charge * discharge != 0.) or max(charge.max(), discharge.max()) > LIMIT):
        raise RuntimeError('Battery constraint violation')
    np.testing.assert_allclose(step, EFF * charge - discharge / EFF, atol=1e-12, rtol=0)
    objective = ((sell - COST) * discharge - buy * charge).sum(axis=1)
    np.testing.assert_allclose(objective, value[:, START], atol=1e-8, rtol=1e-12)
    if (objective < -1e-8).any():
        raise RuntimeError('Idle schedule dominates a scheduled plan')
    return path, charge, discharge


def forecast_plan(issued, risk):
    """Use one archived forecast per day, including all 24 leads issued at midnight."""
    median = issued[..., 2]
    buy = median + risk * (issued[..., 3] - median)
    sell = median - risk * (median - issued[..., 1])
    return plan(buy, sell)


def settle(prices, charge, discharge):
    """Realised prices enter only after scheduling, except for the labelled oracle."""
    return ((prices - COST) * discharge - prices * charge).sum(axis=1)


def simulate(paths, out):
    shape = (len(REGIONS), len(SEEDS), len(SCENARIOS), NDAYS)
    net = np.empty(shape)
    states = np.empty((*shape, 25), dtype=np.uint8)
    midnight = common.FIRST + np.arange(NDAYS) * 86400
    dates = [datetime.fromtimestamp(int(u), common.AEST).date().isoformat() for u in midnight]
    with (out / 'storage_daily.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(('date_AEST', 'issue_unix', 'region', 'seed', 'scenario',
                         'grid_charge_MWh', 'grid_discharge_MWh', 'net_AUD'))
        for ri, r in enumerate(REGIONS):
            with np.load(paths[r], allow_pickle=False) as z:
                origins, y = common.read_timeline(z)
                idx = np.flatnonzero((origins + 36000) % 86400 == 0)
                np.testing.assert_array_equal(origins[idx], midnight)
                delivered = z['target_time_unix'][idx]
                np.testing.assert_array_equal(delivered.ravel(), common.FIRST + np.arange(24 * NDAYS) * 3600)
                prices = y[idx]
                oracle = plan(prices, prices)
                upper = settle(prices, *oracle[1:])
                for si, seed in enumerate(SEEDS):
                    issued = None
                    for i, (model, risk) in enumerate(SCENARIOS):
                        if model == 0:
                            path, charge, discharge = oracle
                        else:
                            if risk == 0.:
                                issued = common.forecast(z, model, seed)[idx]
                            path, charge, discharge = forecast_plan(issued, risk)
                        realised = settle(prices, charge, discharge)
                        if np.any(realised > upper + 1e-7) or not np.isfinite(realised).all():
                            raise RuntimeError('Inconsistent settlement or violation of oracle upper bound')
                        net[ri, si, i], states[ri, si, i] = realised, path
                        # The oracle is deterministic and displayed only once per region and day.
                        if model != 0 or si == 0:
                            writer.writerows(zip(dates, midnight, [r] * NDAYS,
                                                 [seed if model else ''] * NDAYS, [LABELS[i]] * NDAYS,
                                                 charge.sum(1), discharge.sum(1), realised))
                    print(f'{r} {seed} all schedules verified', flush=True)
    np.savez_compressed(out / 'storage_dispatch.npz', regions=REGIONS, seeds=SEEDS, scenarios=LABELS,
                        origin_unix=midnight, energy_grid_MWh=GRID, state_index=states, net_AUD=net)
    return net, dates


def point_estimates(net):
    # net axes are region, seed, scenario, day. Each region-seed panel has equal weight.
    tail_n = (net.shape[-1] + 19) // 20
    annual = net.mean(-1) * .365
    loss = (net < 0).mean(-1) * 100.
    worst = np.partition(net, tail_n - 1, axis=-1)[..., :tail_n].mean(-1)
    regional = np.stack((annual, 100 * annual / annual[..., :1], worst, loss), axis=-1)
    macro = regional.mean(axis=(0, 1))
    # Capture is the ratio of macro revenues, not the mean of regional capture ratios.
    macro[:, 1] = 100 * macro[:, 0] / macro[0, 0]
    return macro, regional


def historical_check(net, out, dates):
    """Compare both contiguous 730-day windows and all 731 leave-one-date-out panels."""
    n = net.shape[-1] - 1
    k = (n + 19) // 20
    daily = net.mean(axis=(0, 1))
    annual = (daily.sum(-1, keepdims=True) - daily) * (.365 / n)
    capture = annual / annual[:1] * 100.
    loss_freq = (net < 0).mean(axis=(0, 1))
    loss = (loss_freq.sum(-1, keepdims=True) - loss_freq) * (100. / n)
    # The sum of the worst k remaining days replaces a removed tail value by rank k+1.
    worst = np.sort(net, axis=-1)[..., :k+1]
    tail = (worst[..., :k].sum(-1, keepdims=True) +
            np.maximum(worst[..., k:] - net, 0.)).mean(axis=(0, 1)) / k
    all_subsets = np.stack((annual, capture, tail, loss), axis=-1)
    np.testing.assert_allclose(all_subsets[:, -1], point_estimates(net[..., :-1])[0], atol=1e-8)
    np.testing.assert_allclose(all_subsets[:, 0], point_estimates(net[..., 1:])[0], atol=1e-8)
    matches = np.ones(n + 1, dtype=bool)
    checks = []
    for i, label in enumerate(LABELS):
        for j, metric in enumerate(METRICS):
            vals = all_subsets[i, :, j]
            printed = LEGACY[label][j] if label in LEGACY else None
            count = None
            if printed is not None:
                match = vals.round(1) == printed
                count = int(match.sum())
                matches &= match
            checks.append(dict(scenario=label, metric=metric, historical=printed,
                               first_730=vals[-1], last_730=vals[0], min_730=vals.min(),
                               max_730=vals.max(), matching_subsets=count))
    common.write_csv(out / 'storage_730_check.csv', checks)
    return [dates[i] for i in np.flatnonzero(matches)]


def boot_tail(net, starts, weights, counts):
    """Recompute the worst ceil(5% n) days in each resampled region and seed."""
    block_id = np.searchsorted(starts, np.arange(NDAYS), side='right') - 1
    tail_n = (counts + 19) // 20
    result = np.zeros((len(counts), len(SCENARIOS)))
    for panel in net.reshape(-1, len(SCENARIOS), NDAYS):
        for i, daily in enumerate(panel):
            order = np.argsort(daily)
            # Each sorted day occurs as many times as its entire calendar block.
            # Expand the prefix until it contains every draw's lower tail.
            prefix = min(128, NDAYS)
            while True:
                selected = order[:prefix]
                copies = weights[:, block_id[selected]]
                if (copies.sum(1) >= tail_n).all():
                    break
                if prefix == NDAYS:
                    raise RuntimeError('Bootstrap tail size exceeds resample')
                prefix = min(prefix * 2, NDAYS)
            prior = np.cumsum(copies, axis=1) - copies
            used = np.minimum(copies, np.maximum(tail_n[:, None] - prior, 0))
            np.testing.assert_array_equal(used.sum(1), tail_n)
            result[:, i] += (used * daily[selected]).sum(1) / tail_n
    return result / (len(REGIONS) * len(SEEDS))


def paired(net, point, out):
    comparisons = [((m, .25), (m, 0.)) for m in MODELS]
    for a in (0., .25):
        comparisons.extend(((m, a), (25, a)) for m in MODELS if m != 25)
        comparisons.extend(((m, a), (r, a)) for m, r in ((27, 28), (27, 29), (28, 29)))
    rows = []
    for days in common.BLOCKS:
        starts, weights, counts = common.resample(NDAYS, days)
        def block_mean(daily):
            totals = np.add.reduceat(daily.mean(axis=(0, 1)), starts, axis=-1)
            return (weights @ totals.T) / counts[:, None]
        annual = block_mean(net) * .365
        loss = block_mean(net < 0) * 100.
        capture = annual / annual[:, :1] * 100.
        tails = boot_tail(net, starts, weights, counts)
        samples = np.stack((annual, capture, tails, loss), axis=-1)
        for cand, ref in comparisons:
            c, r = SCENARIOS.index(cand), SCENARIOS.index(ref)
            for j, metric in enumerate(METRICS):
                delta = point[c, j] - point[r, j]
                draws = samples[:, c, j] - samples[:, r, j]
                rows.append(dict(candidate=LABELS[c], reference=LABELS[r], metric=metric,
                                 block_days=days, **common.interval(delta, draws)))
    common.write_csv(out / 'storage_paired.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    net, dates = simulate(common.inputs(args.archive), out)
    macro, panels = point_estimates(net)
    rows, runs = [], []
    for i, (m, risk) in enumerate(SCENARIOS):
        key = dict(scenario=LABELS[i], model=common.MODELS.get(m, 'oracle'), risk=risk)
        rows.append(dict(**key, **dict(zip(METRICS, macro[i]))))
        for ri, r in enumerate(REGIONS):
            for si, s in enumerate(SEEDS):
                if m != 0 or si == 0:
                    runs.append(dict(**key, region=r, seed=s if m else None,
                                     **dict(zip(METRICS, panels[ri, si, i]))))
    common.write_csv(out / 'storage_summary.csv', rows)
    common.write_csv(out / 'storage_runs.csv', runs)
    omissions = historical_check(net, out, dates)
    paired(net, macro, out)
    report = dict(**common.provenance(Path(__file__).resolve(), Path(common.__file__).resolve()),
                  days=NDAYS, first_day=dates[0], last_day=dates[-1], timezone='AEST UTC+10',
                  assumptions=dict(grid_MWh=[2., 18., .5], start_end_MWh=10., max_MW=LIMIT,
                                   charge_efficiency=EFF, discharge_efficiency=EFF,
                                   cost_AUD_per_grid_MWh_discharged=COST, tie='lower next energy'),
                  convention='365 * mean daily net. Macro capture is ratio of macro means. '
                             'Tail mean averages the lowest ceil(5% * days) returns per region and seed. '
                             'Loss is strictly negative. Oracle repeated only along seed axis in NPZ.',
                  checked=['midnight issue for each non-overlapping 24-hour day',
                           'forecast schedules use only same-issue prices, excluding oracle',
                           'storage limits, terminal equality, no simultaneous charge and discharge',
                           'grid exchange, DP objective, idle lower bound and realised oracle upper bound'],
                  legacy='730 omitted date unreported. Matching rounded cells are a consistency check only.',
                  omitted_dates_matching_all_52_cells=omissions)
    common.write_json(out / 'storage_audit.json', report)
    print(f'{NDAYS} days. Historical table compatible with {len(omissions)} single-date omissions.')


if __name__ == '__main__':
    main()
