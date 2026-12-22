"""Change endpoint pooling only, retaining full-horizon feedback and the frozen LS-ACI constants."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.special import xlogy
from scripts.ae_v4 import panels as p
from scripts.ae_v5 import stats
from scripts.ae_v5.common import ca, ARCH, OUT, dump, provenance
from online_calibrator import _project_monotonic_from_median

DEST = OUT / "feedback"


def replay(q, y, origins, groups=1, delay=24):
    """One, three or 24 adjacent groups. Delay is in hours from the issue time."""
    q = np.sort(q.astype(float), axis=-1)
    if groups not in (1,3,24) or delay < 24 or not np.all(np.diff(origins)>0):
        raise ValueError("Unsafe calibration indices")
    opts = ca.COMMON
    lo, hi = np.log(opts["kappa_bounds"])
    left = np.searchsorted(origins,origins-opts["w_loc"]*86400,side="right")
    right = np.searchsorted(origins,origins-delay*3600,side="right")
    resid = y-q[...,2]
    scale = np.concatenate([np.minimum(q[:,:,:2]-q[:,:,2:3],-opts["s_min"]),
                             np.maximum(q[:,:,3:]-q[:,:,2:3],opts["s_min"])],axis=2)
    z = np.zeros((groups,4))
    group_id = np.arange(24)//(24//groups)
    expected = np.array([.05,.1,.1,.05])
    out = np.empty_like(q)
    j = 0
    for i in range(len(q)):
        while j < right[i]:
            event = np.column_stack([y[j,:,None] < out[j,:,:2],y[j,:,None] > out[j,:,3:]])
            rates = event.reshape(groups,-1,4).mean(1)
            z = np.clip((1-ca.ACI["rho"])*z + ca.ACI["eta"]*(rates-expected),lo,hi)
            j += 1
        m = q[i,:,2].copy()
        if j>left[i]:
            shift = np.median(resid[left[i]:j],axis=0)
            m += opts["beta_loc"]*np.clip(shift,-opts["c_loc"],opts["c_loc"])
        ends = m[:,None] + np.exp(z)[group_id]*scale[i]
        out[i] = _project_monotonic_from_median(np.column_stack([ends[:,:2],m,ends[:,2:]]))
    return out


def nonrejection(miss):
    # Christoffersen, independence on transitions, unconditional rate on all days.
    def ll(x, n, p):
        return xlogy(x,p)+xlogy(n-x,1-p)
    hit = miss.astype(float)
    n, x = len(hit), hit.sum(0)
    uc = 2*(ll(x,n,x/n)-ll(x,n,.20))
    a, b = hit[:-1], hit[1:]
    n1, x1 = a.sum(0), (a*b).sum(0)
    n0, x0 = len(a)-n1, b.sum(0)-x1
    independent = ll(b.sum(0),len(a),b.mean(0))
    markov = ll(x0,n0,x0/n0.clip(min=1))+ll(x1,n1,x1/n1.clip(min=1))
    return (uc+2*(markov-independent) <= 5.991464547107979).astype(float)*100


def worker(args):
    r,s,path = args
    panel = {}
    with np.load(path) as ar:
        o,y = ca.read_timeline(ar)
        pd, valid = p.predispatch(r,o)
        tree = ca.forecast(ar,24,s)
        for name, (a,b) in {"tree":(24,25), **p.MODELS}.items():
            raw = tree if a==24 else p.blend(ca.forecast(ar,a,s),tree)
            warm = ca.forecast(ar,b,s)
            risk = valid & (pd>=300)
            panel[name+"_prior"] = stats.masked(stats.metrics(warm,y),risk)
            for g in (1,3,24):
                q = replay(raw,y,o,g)
                if g == 1:
                    np.testing.assert_allclose(q,p.aci(raw,y,o),rtol=1e-11,atol=1e-9)
                prefix = 96
                changed = y[:prefix].copy()
                changed[48:] += 1e4
                check = replay(raw[:prefix],changed,o[:prefix],g)
                np.testing.assert_array_equal(check[:72],q[:72])
                metrics = stats.metrics(q,y)
                panel[f"{name}_{g}"] = stats.masked(metrics,np.ones_like(y,dtype=bool))
                day_miss = metrics[::24,:,4] == 0
                panel[f"{name}_{g}_lead"] = np.column_stack([metrics.mean(0),
                                       abs(metrics[:,:,4].mean(0)-80),nonrejection(day_miss)])
            print("verified",r,s,name,flush=True)
    f = DEST/f"{r}_{s}.npz"
    np.savez_compressed(f,**panel)
    return f


def main():
    DEST.mkdir(exist_ok=True)
    paths = ca.inputs(ARCH)
    info = provenance(__file__,stats.__file__)
    jobs = [(r,s,paths[r]) for r in ca.REGIONS for s in ca.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        files = list(pool.map(worker,jobs))
    records = {}
    for file in files:
        with np.load(file) as z:
            for k in z.files:
                records.setdefault(k,[]).append(z[k])
    records = {k:np.stack(v).reshape(3,3,*v[0].shape).mean(1) for k,v in records.items()}
    rows, lead = [], []
    for name in ["tree",*p.MODELS]:
        for arm in ("prior","1","3","24"):
            key = name+"_"+arm
            data = records[key]
            stats.report(rows,data,stats.KEYS,dict(model=name,group=arm,vs="level"),intervals=False)
            ref = "tree_prior" if arm=="prior" else name+"_1"
            if key!=ref:
                stats.report(rows,stats.difference(data,records[ref]),stats.KEYS,
                             dict(model=name,group=arm,vs=ref))
            if arm=="prior":
                continue
            values = records[key+"_lead"]
            for r, arr in zip([*ca.REGIONS,"mean"],[*values,values.mean(0)]):
                for h, val in enumerate([arr.mean(0),*arr]):
                    lead.append(dict(model=name,group=arm,region=r,lead=h,
                                **dict(zip([*stats.KEYS,"abs_error_pp","cc_not_rejected_pct"],val))))
    ca.write_csv(DEST/"results.csv",rows)
    ca.write_csv(DEST/"lead.csv",lead)
    dump(DEST/"source.json",dict(**info,panels={f.name:ca.digest(f) for f in files},archives=ca.EXPECTED))
    print("complete",len(lead),len(rows))


if __name__=="__main__":
    main()
