"""Paired summaries: ratios within regions, equal weights across regions."""
from functools import lru_cache
import numpy as np
from scripts.ae_v5.common import ca

KEYS = ["qs", "mae", "p90", "p95", "c80", "width", "low", "high"]


def metrics(q, y):
    if not np.isfinite(q).all() or (np.diff(q, axis=-1) < 0).any():
        raise ValueError("Invalid quantiles")
    e = y[..., None] - q
    loss = np.maximum(ca.TAU*e, (ca.TAU-1)*e)
    low, high = e[...,1] < 0, e[...,3] > 0
    return np.stack([2*loss.mean(-1), abs(e[...,2]), loss[...,3], loss[...,4],
                     100*~(low|high), q[...,3]-q[...,1], 100*low, 100*high], -1)


def masked(v, mask, step=24):
    mask = np.broadcast_to(mask, v.shape[:2])
    per_issue = np.column_stack([mask.sum(1), np.einsum("ij,ijk->ik", mask, v)])
    return np.add.reduceat(per_issue, np.arange(0, len(v), step), axis=0)


def daily(a):
    return np.column_stack([np.ones(len(a)), a])


@lru_cache(maxsize=24)
def blocks(n, length):
    starts, w, _ = ca.resample(n, length)
    return starts, w


def ratio(x):
    denom = x[..., :1]
    return np.divide(x[...,1:], denom, out=np.full(x[...,1:].shape, np.nan), where=denom>0)


def report(rows, data, keys, fields, groups=ca.REGIONS, intervals=True):
    # data: region x calendar day x (denominator, numerators...). The denominator
    # must not be allowed to vary across seeds within a region.
    points = ratio(data.sum(axis=1))
    if not np.isfinite(points).all():
        raise ValueError(f"Empty stratum: {fields}")
    for region, values in zip([*groups, "mean"], [*points, points.mean(0)]):
        rows.append(dict(**fields, region=region, block=0, statistic="estimate",
                         **dict(zip(keys, values))))
    if not intervals:
        return
    for days in ca.BLOCKS:
        starts, w = blocks(data.shape[1], days)
        totals = np.add.reduceat(data, starts, axis=1)
        draws = ratio(w @ totals)
        for region, d in zip([*groups, "mean"], [*draws, draws.mean(0)]):
            if not np.isfinite(d).all():
                continue
            for label, v in zip(("low95","high95"), np.percentile(d,[2.5,97.5], axis=0)):
                rows.append(dict(**fields, region=region, block=days, statistic=label,
                                 **dict(zip(keys, v))))


def difference(a, b):
    np.testing.assert_allclose(a[...,0], b[...,0], rtol=0, atol=0)
    return np.concatenate([a[..., :1], a[...,1:]-b[...,1:]],axis=-1)
