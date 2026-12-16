"""Daily transfer diagnostic on the five published epftoolbox ensembles.

No Australian inputs, cross-market pooling, model fitting, or market-specific tuning.
Run on server93: python scripts/ae_revision/markets.py --data ../markets --out ../out/markets
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import calibration as ua
sys.path.insert(0, str(ua.CALIBRATOR.parent))
from online_calibrator import calibrate_trajectory_ls_aci

REV = '47d6e0629f65ebd19d3c12cb5689dbad0c2ea078'
SOURCE = 'https://github.com/jeslago/epftoolbox/tree/' + REV + '/forecasts'
FILES = {
    'NP': '683fd04acca5b0593eaf5afeb06b6d9bfae1f9efb8d4ac7555c1182382674849',
    'PJM': '35c4ce9426dfd43857c8067e86f746c22ad3ab3e45b88a691fbf4cb49b13e998',
    'DE': '1577f8ae0851fb536e654b69608c94840a9813aa5776d04691dd5ec1a2a3ea13',
    'FR': '671d65842180fd7fc0f603eca6281f4ddc581983cbfb4991e97e291d5d88ab08',
    'BE': '112c5e17774151784bb4aa5f031e3633c9d3595b18baae7945fb64878970c28d',
}
N = 364
COLS = ['Real price', 'LEAR Ensemble', 'DNN Ensemble']


def quantiles(pred, y):
    # For day d, only previous auction results d-364,...,d-1 are available.
    err = y - pred
    return np.stack([pred[d, :, None] + np.quantile(err[d-N:d], ua.TAU, axis=0).T
                     for d in range(N, len(y))])


def evaluate(file, m):
    if ua.digest(file) != FILES[m]:
        raise ValueError(f'Wrong release for {m}')
    df = pd.read_csv(file, index_col=0, parse_dates=[0])[COLS]
    expect = pd.date_range(df.index[0].normalize(), periods=2*N*24, freq='h')
    if not df.index.equals(expect) or not np.isfinite(df.to_numpy()).all():
        raise ValueError(f'Invalid time grid or prices in {m}')
    truth, lear, dnn = df.to_numpy().T.reshape(3, 2*N, 24)
    origins = df.index[N*24::24].asi8 // 10**9
    rows = []
    for name, pred in [('LEAR', lear), ('DNN', dnn)]:
        raw = quantiles(pred, truth)
        y = truth[N:]
        opts = {**ua.COMMON, **ua.ACI}
        aci, _ = calibrate_trajectory_ls_aci(raw, y, origins, **opts)
        fixed, _ = calibrate_trajectory_ls_aci(raw, y, origins, **dict(opts, eta=0.))
        sym = ua.symmetric(fixed, y, origins)
        # Future realisations, including the current one, must not change a prediction.
        cut = N//2
        fake = truth.copy()
        fake[N+cut:] += 5000.
        alt = quantiles(pred, fake)
        test, _ = calibrate_trajectory_ls_aci(alt, fake[N:], origins, **opts)
        np.testing.assert_array_equal(test[:cut+1], aci[:cut+1])
        raw_scores = ua.scores(raw, y)
        for rule, q in [('raw', raw), ('location_floor', fixed), ('Sym-ACI', sym), ('LS-ACI', aci)]:
            scores = ua.scores(q, y)
            row = dict(market=m, model=name, rule=rule, start=str(df.index[N*24].date()),
                       end=str(df.index[-1].date()), days=N, **dict(zip(ua.METRICS, scores.mean(0))))
            diff = scores[:, 0] - raw_scores[:, 0]
            row['delta_qs'] = diff.mean()
            for k in [7, 14]:
                means = diff.reshape(-1, k).mean(1)
                ix = np.random.default_rng(2026).integers(len(means), size=(20000, len(means)))
                lo, hi = np.quantile(means[ix].mean(1), [.025,.975])
                row[f'lo{k}'], row[f'hi{k}'] = lo, hi
            rows.append(row)
    return rows


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    rows = [r for m in FILES for r in evaluate(args.data / (m + '.csv'), m)]
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out / 'markets.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(source=SOURCE, files_sha256=FILES, issue_frequency='daily', history_days=N,
                test_days=N, cold_start=True, settings={**ua.COMMON, **ua.ACI},
                source_sha256={f.name:ua.digest(f) for f in
                               (Path(__file__), Path(ua.__file__), ua.CALIBRATOR)},
                python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                base=ua.BASE_COMMIT, branch=ua.BRANCH, placebo_future_perturbation='passed',
                block_days=[7,14], draws=20000, seed=2026, interval='paired percentile, pointwise')
    (args.out / 'markets.json').write_text(json.dumps(meta, indent=2)+'\n')
    for r in rows:
        if r['rule'] in ('raw', 'LS-ACI'):
            print(r['market'],r['model'],r['rule'],*(round(r[k],3) for k in
                  ['qs','cov80_pct','width80','delta_qs','lo7','hi7']))
