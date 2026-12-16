"""Paired comparisons from archived electricity price forecasts.

Usage: python3 paired_intervals.py /path/to/epf-drift-adaptation-v1 > paired_intervals.json
Requires NumPy. No training or new forecasts. The archived main comparison is a control.
"""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

REGIONS = ('NSW1','QLD1','TAS1')
MODELS = ('Route1_RollLGBM+LS-ACI','Unified_DLinear+LS-ACI',
          'Unified_Full+LS-ACI','Unified_PatchTST+LS-ACI')
SEEDS = (2026,2027,2028)
TAU = np.array([.05,.10,.50,.90,.95])
N = 17521
BLOCK = 24 * 7
B = 2000
SEED = 2026
THRESHOLD = 300

def digest(path):
    with path.open('rb') as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()

def interval(estimate, draws):
    return [float(estimate), *map(float, np.percentile(draws, [2.5,97.5]))]

def main(root):
    manifest = json.loads((root/'manifest_sha256.json').read_text())['files']
    inputs = {}
    def verified(name):
        data = root/name
        inputs[name] = digest(data)
        assert inputs[name] == manifest[name]['sha256'], name
        return data
    archive = json.loads(verified('evaluation/test_results.json').read_text())
    metrics = ('QS','MAE','high_coverage_pp','high_QS')
    # Arrays store per-origin contributions. For high prices the denominator
    # counts eligible leads at each origin, then aggregates within region.
    raw = np.zeros((len(REGIONS),len(MODELS),N,len(metrics)))
    denom = np.ones((len(REGIONS),1,N,len(metrics)))
    counts = {}
    for ri, reg in enumerate(REGIONS):
        with np.load(verified('predictions_2023_2024/'+reg+'_test_predictions.npz'),
                     allow_pickle=False) as z:
            y = z['actual'].astype('float64')
            o, targets = z['origin_unix'], z['target_time_unix']
            assert y.shape==(N,24) and np.isfinite(y).all()
            np.testing.assert_allclose(z['quantile_levels'],TAU)
            assert np.all(np.diff(o)==3600)
            if ri==0:
                orig = o.copy()
            np.testing.assert_array_equal(o,orig)
            np.testing.assert_array_equal(targets,o[:,None]+np.arange(24)*3600)
            np.testing.assert_allclose(y[:-1,1:],y[1:,:-1],atol=1e-6,rtol=0)
            mask = y >= THRESHOLD
            counts[reg] = {'region_hours':int(len(np.unique(targets[mask]))),
                           'forecast_pairs':int(mask.sum())}
            denom[ri,0,:,2:] = mask.sum(axis=1)[:,None]
            for mi,model in enumerate(MODELS):
                for s in SEEDS:
                    q = z[f'{model}__seed{s}'].astype('float64')
                    assert np.isfinite(q).all() and q.shape==(N,24,5)
                    assert np.all(np.diff(q,axis=-1)>=0)
                    errors = y[...,None]-q
                    qs = 2*np.maximum(TAU*errors,(TAU-1)*errors).mean(axis=-1)
                    hit = (y>=q[...,1]) & (y<=q[...,3])
                    vals = np.stack([qs.mean(1), np.abs(errors[...,2]).mean(1),
                                     100*(hit & mask).sum(1), (qs*mask).sum(1)],axis=1)
                    raw[ri,mi] += vals / len(SEEDS)
    est = (raw.sum(axis=2)/denom.sum(axis=2)).mean(axis=0)
    for mi,model in enumerate(MODELS):
        m = archive['methods'][model]
        sp = m['by_regime_macro']['spike_ge_300']
        np.testing.assert_allclose(est[mi], [m['macro_mean']['qs'],m['macro_mean']['mae'],
                                             100*sp['cov80'],sp['qs']],atol=1e-4,rtol=0)
    # Seven-day blocks are sampled synchronously across forecasts and regions.
    idx = np.arange(0,N,BLOCK)
    nb = len(idx)
    assert nb==105
    sampled = np.random.default_rng(SEED).integers(0,nb,size=(B,nb))
    weights = np.array([np.bincount(x,minlength=nb) for x in sampled])
    def totals(a):
        return np.einsum('kb,rmbj->krmj', weights, np.add.reduceat(a,idx,axis=2),optimize=True)
    d = totals(denom)
    assert np.all(d>0)
    means = (totals(raw)/d).mean(axis=1)
    # Per endpoint, use a Bonferroni sensitivity analysis for three blends.
    # The per-comparison error probability is 0.05/3, split between two tails.
    families = {}
    cutoff = 100 * 0.05 / (2 * (len(MODELS)-1))
    pairs = {}
    for mi,model in enumerate(MODELS[1:],1):
        pairs[model] = {k:interval(est[mi,j]-est[0,j],means[:,mi,j]-means[:,0,j])
                        for j,k in enumerate(metrics)}
        families[model] = {k:np.percentile(means[:,mi,j]-means[:,0,j],
                            [cutoff,100-cutoff]).tolist() for j,k in enumerate(metrics)}
    # The full blend vs tree was already estimated in the original evaluation.
    ctrl = next(x for x in archive['bootstrap_comparisons'].values()
                if x['cand']==MODELS[2] and x['ref']==MODELS[0])
    for k in ('QS','MAE'):
        prior = ctrl[k.lower()+'_diff']
        np.testing.assert_allclose(pairs[MODELS[2]][k],
            [prior[x] for x in ('mean_diff','ci_low','ci_high')],atol=1e-4,rtol=0)
    print(json.dumps(dict(source_sha256=digest(Path(__file__)), numpy=np.__version__,
        archived_forecast_commit=archive['git_provenance']['git_commit'],inputs_sha256=inputs,
        threshold=THRESHOLD, counts=counts, block_hours=BLOCK,blocks=nb,replicates=B,seed=SEED,
        columns=['estimate','lower_95','upper_95'],reference=MODELS[0],
        high_coverage_percent={m:interval(est[i,2],means[:,i,2]) for i,m in enumerate(MODELS)},
        differences=pairs,bonferroni_by_endpoint=families),indent=2))

if __name__=='__main__':
    main(Path(sys.argv[1]))
