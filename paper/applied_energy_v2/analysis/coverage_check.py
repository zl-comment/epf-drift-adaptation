"""Check weights, interval widths, and block sensitivity from deposited predictions.

Run with NumPy and Python 3: python3 coverage_check.py /path/to/epf-drift-adaptation-v1 > coverage_check.json
No models are fitted. Each regional contribution is first averaged over seeds.
"""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

REGIONS = ('NSW1', 'QLD1', 'TAS1')
MODELS = ('Route1_RollLGBM+LS-ACI', 'Unified_DLinear+LS-ACI',
          'Unified_Full+LS-ACI', 'Unified_PatchTST+LS-ACI')
SEEDS = (2026, 2027, 2028)
TAU = np.array([.05, .10, .50, .90, .95])
N = 17521
RNG_SEED = 2026
DRAWS = 20000
METRICS = ('QS', 'MAE', 'high_coverage_pp', 'high_QS', 'high_width80',
           'high_above90_pp', 'high_below10_pp')


def digest(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main(root):
    manifest = json.loads((root/'manifest_sha256.json').read_text())['files']
    inputs = {}

    def verified(name):
        path = root/name
        inputs[name] = digest(path)
        assert inputs[name] == manifest[name]['sha256']
        return path

    archive = json.loads(verified('evaluation/test_results.json').read_text())
    origin = None
    raw = np.zeros((3, 4, N, len(METRICS)))
    denom = np.ones((3, 1, N, len(METRICS)))
    n_high = []
    for ri, reg in enumerate(REGIONS):
        with np.load(verified('predictions_2023_2024/'+reg+'_test_predictions.npz'),
                     allow_pickle=False) as z:
            y = z['actual'].astype('float64')
            assert y.shape == (N, 24) and np.isfinite(y).all()
            if origin is None:
                origin = z['origin_unix']
            assert np.all(np.diff(origin) == 3600)
            np.testing.assert_array_equal(origin, z['origin_unix'])
            np.testing.assert_array_equal(z['target_time_unix'], origin[:, None]+3600*np.arange(24))
            np.testing.assert_allclose(TAU, z['quantile_levels'])
            high = y >= 300.
            n_high.append(int(high.sum()))
            denom[ri, 0, :, 2:] = high.sum(axis=1)[:, None]
            for mi, method in enumerate(MODELS):
                for seed in SEEDS:
                    q = z[method+'__seed'+str(seed)].astype('float64')
                    assert q.shape == (N, 24, 5) and np.isfinite(q).all()
                    assert np.all(np.diff(q, axis=2) >= 0.)
                    e = y[..., None]-q
                    qs = 2*np.maximum(TAU*e, (TAU-1)*e).mean(axis=2)
                    above = y > q[..., 3]
                    below = y < q[..., 1]
                    cols = [qs.mean(1), abs(e[..., 2]).mean(1),
                            100*(high & ~(above | below)).sum(1), (high*qs).sum(1),
                            (high*(q[..., 3]-q[..., 1])).sum(1),
                            100*(high & above).sum(1), 100*(high & below).sum(1)]
                    raw[ri, mi] += np.stack(cols, axis=1)/len(SEEDS)

    regional = raw.sum(2)/denom.sum(2)
    macro = regional.mean(0)
    pooled = raw.sum((0, 2))/denom.sum((0, 2))
    for i, name in enumerate(MODELS):
        ref = archive['methods'][name]
        sp = ref['by_regime_macro']['spike_ge_300']
        np.testing.assert_allclose(macro[i, :4], [ref['macro_mean']['qs'], ref['macro_mean']['mae'],
                                                  100*sp['cov80'], sp['qs']], atol=1e-4, rtol=0)
    np.testing.assert_allclose(regional[:, :, [2, 5, 6]].sum(2), 100.)
    np.testing.assert_allclose(np.average(regional[:, :, 2:], weights=n_high, axis=0), pooled[:, 2:])
    results = {}
    for days in (7, 14):
        starts = np.arange(0, N, days*24)
        nb = len(starts)
        picks = np.random.default_rng(RNG_SEED).integers(nb, size=(DRAWS, nb))
        weights = np.array([np.bincount(row, minlength=nb) for row in picks])
        def total(a):
            return np.einsum('kb,rmbj->krmj', weights, np.add.reduceat(a, starts, axis=2), optimize=True)
        n = total(denom)
        good = np.all(n[..., 2] > 0, axis=(1, 2))
        est = (total(raw)[good]/n[good]).mean(1)
        diff = est[:, 1:]-est[:, :1]
        # Four outcomes in the original paired table crossed with three blends.
        # Width and the upper and lower miss shares are descriptive only.
        a = 0.025/12
        bounds = np.quantile(diff[..., :4], [a, .025, .975, 1-a], axis=0)
        results[days] = dict(blocks=nb, valid_draws=int(good.sum()),
                             limits_by_blend_metric=bounds.transpose(1, 2, 0).tolist())
    print(json.dumps(dict(source_sha256=digest(Path(__file__)), numpy=np.__version__,
        archived_forecast_commit=archive['git_provenance']['git_commit'], input_sha256=inputs,
        regions=REGIONS, methods=MODELS, metrics=METRICS, high_pairs_by_region=n_high,
        regional=regional.tolist(), macro=macro.tolist(), pooled=pooled.tolist(),
        seed=RNG_SEED, replicates=DRAWS, block_days=results,
        limit_probabilities=[a, .025, .975, 1-a]), indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
