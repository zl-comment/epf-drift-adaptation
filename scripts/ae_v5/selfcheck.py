"""Small deterministic identities. Run with run.sh selfcheck on the experiment host."""
import numpy as np
from scripts.ae_v5 import feedback as fb, stats, dispatch
from scripts.ae_v4 import panels as p


def main():
    rng = np.random.default_rng(2026)
    q = np.sort(rng.normal(60,110,(144,24,5)),axis=-1)
    other = np.sort(rng.normal(90,150,q.shape),axis=-1)
    truth = rng.normal(35,135,q.shape[:2])
    starts = np.arange(len(q))*3600
    np.testing.assert_allclose(fb.replay(q,truth,starts),p.aci(q,truth,starts),atol=1e-9)
    for g in (1,3,24):
        for delay in (24,48):
            base = fb.replay(q,truth,starts,g,delay)
            fake = truth.copy()
            fake[60:] = 1e6
            after = fb.replay(q,fake,starts,g,delay)
            np.testing.assert_array_equal(base[:60+delay],after[:60+delay])
            if np.array_equal(base[60+delay:],after[60+delay:]):
                raise AssertionError("No response to mature outcomes")
    # With zero penalty only the center can change a plan.
    for risk in (0,.25):
        cube = {k:dispatch.simulate(truth,dispatch.mix(q,other,k),risk)[0] for k in range(8)}
        for k, base in ((0,q),(7,other)):
            np.testing.assert_allclose(cube[k][:,:10],p.dispatch(base,truth,risk))
        shap = dispatch.split(cube)
        if not risk:
            for k in ("shap_upper","shap_lower"):
                np.testing.assert_allclose(shap[k],0,atol=1e-9)
        for v in cube.values():
            np.testing.assert_allclose(v[:,0],v[:,2]-v[:,1]-v[:,3],atol=1e-8)
    a = stats.masked(stats.metrics(q,truth),truth>=150)
    b = stats.masked(stats.metrics(other,truth),truth>=150)
    np.testing.assert_allclose(stats.ratio(stats.difference(a,b).sum(0)),
                               stats.ratio(a.sum(0))-stats.ratio(b.sum(0)),atol=1e-8)
    print("Passed: delayed feedback at both cutoffs, pooling, intervention identity, cash and ratios.")


if __name__=="__main__":
    main()
