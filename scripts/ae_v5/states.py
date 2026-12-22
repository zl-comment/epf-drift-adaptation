"""Market states fixed from training prices. Comparisons use a common cold start."""
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.ae_v4 import fit as old, panels as p
from scripts.ae_v5 import stats
from scripts.ae_v5.common import V4, ca, ARCH, OUT, SEED, dump, provenance

DEST = OUT / "states"
old.OUT = V4
nn = old.nn


def prepare(r):
    tr, _, ev = old.inputs(r)
    def signals(sp):
        x = nn.invert_target_values(sp.inputs["history_values"][...,0],sp.metadata,dtype=np.float64)
        if x.shape[1]!=72:
            raise ValueError(x.shape)
        scale = (np.percentile(x,75,axis=1)-np.percentile(x,25,axis=1))/1.349
        change = abs(np.median(x[:,-24:],axis=1)-np.median(x[:,:48],axis=1))
        return scale, change, np.median(x,axis=1)
    st, ct, _ = signals(tr)
    s,c,m = signals(ev)
    qs,qc = np.percentile(st,75),np.percentile(ct,75)
    high, move = s>qs,c>qc
    p0, valid = p.predispatch(r,ev.origin_unix)
    _, data = nn.norm.extract_raw_predispatch_rrp(ev)
    np.testing.assert_allclose(p0[valid],data[valid],rtol=1e-5,atol=.001)
    floor = max(10.,np.percentile(st,10))
    ceil = max(floor+1.,np.percentile(st,99))
    scale = np.clip(s,floor,ceil)
    outside = abs(data-m[:,None])>8*scale[:,None]
    masks = {"all":np.ones(len(ev),bool), "wide":high, "narrow":~high,
             "shift":move,"stable":~move,"wide_shift":high&move,"wide_stable":high&~move,
             "narrow_shift":~high&move, "narrow_stable":~high&~move}
    with np.load(ARCH/"predictions_2023_2024"/f"{r}_test_predictions.npz") as a:
        o,y = ca.read_timeline(a)
    np.testing.assert_array_equal(ev.origin_unix,o)
    np.testing.assert_allclose(ev.actual,y,rtol=0,atol=1e-5)
    other = dict(excess=valid&outside,inside=valid&~outside,
                 bad_price=valid&(abs(p0-y)>=300),actual=y>=300,prior=valid&(p0>=300),
                 false_alarm=valid&(p0>=300)&(y<300), valid=valid)
    np.savez_compressed(DEST/f"{r}_mask.npz",**masks,**other)
    dump(DEST/f"{r}_group.json",dict(train_scale_q75=qs,train_move_q75=qc,
         floor=floor,ceiling=ceil,source=ca.digest(V4/f"{r}.npz"),
         origin_counts={k:int(v.sum()) for k,v in masks.items()},
         pair_counts={k:int(v.sum()) for k,v in other.items()}))
    print("prepared",r,flush=True)


def prior_fit(root,r,name,arm,o,y):
    f = root/"fits"/f"{r}_{name}_{arm}.npz"
    meta = json.loads(f.with_suffix(".json").read_text())
    spec = meta["spec"]
    if (ca.digest(f)!=meta["sha256"] or spec["seed"]!=SEED or spec["region"]!=r or
            spec["arm"]!=arm or spec["model"]!=name):
        raise ValueError(f)
    with np.load(f) as data:
        np.testing.assert_array_equal(data["origin_unix"],o)
        np.testing.assert_allclose(data["actual"],y,rtol=0,atol=1e-5)
        return data["quantiles"].astype(float)


def state_job(args):
    r,s,path = args
    out = {}
    corr = []
    with np.load(DEST/f"{r}_mask.npz") as data:
        groups = {k:data[k] for k in data.files if data[k].ndim==1}
    def summarize(name,q):
        v = stats.metrics(q,y)
        for tag, mask in groups.items():
            out[name+"_"+tag] = stats.masked(v,mask[:,None])
    with np.load(path) as ar:
        o,y = ca.read_timeline(ar)
        t = ca.forecast(ar,24,s)
        tc = p.aci(t,y,o)
        summarize("tree",tc)
        if s==SEED:
            fixed = prior_fit(V4,r,"lightgbm","global",o,y)
        for name,(code,_) in p.MODELS.items():
            n = ca.forecast(ar,code,s)
            nc = p.aci(n,y,o)
            bc = p.aci(p.blend(n,t),y,o)
            summarize(name+"_net",nc)
            summarize(name+"_blend",bc)
            if s==SEED:
                glob = ca.forecast(ar,10,s) if name=="full" else prior_fit(V4,r,name,"global",o,y)
                for tag,base,tree in (("fixed",n,fixed),("global",glob,t),("control",glob,fixed)):
                    summarize(name+"_"+tag,p.aci(p.blend(base,tree),y,o))
            for tag, mask in groups.items():
                a,b = (y-tc[...,2])[mask].ravel(),(y-nc[...,2])[mask].ravel()
                corr.append(dict(model=name,region=r,seed=s,state=tag,origins=int(mask.sum()),
                      pearson=float(np.corrcoef(a,b)[0,1]),opposite_pct=100*np.mean(a*b<0),
                      blend_mae=float(np.abs(y[mask]-bc[mask,:,2]).mean()),
                      tree_mae=float(abs(a).mean()),net_mae=float(abs(b).mean())))
            print(r,s,name,flush=True)
    f = DEST/f"{r}_{s}.npz"
    np.savez_compressed(f,**out)
    return f,corr


def main():
    DEST.mkdir(exist_ok=True)
    info = provenance(__file__,stats.__file__)
    paths = ca.inputs(ARCH)
    jobs = [(r,s,paths[r]) for r in ca.REGIONS for s in ca.SEEDS]
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(prepare,ca.REGIONS))
        result = list(pool.map(state_job,jobs))
    ca.write_csv(DEST/"errors.csv",[row for _,corr in result for row in corr])
    data = {}
    for f,_ in result:
        with np.load(f) as z:
            for key in z:
                data.setdefault(key,[]).append(z[key])
    rows = []
    groups = json.loads((DEST/"NSW1_group.json").read_text())["origin_counts"]
    for state in groups:
        def values(arm, single=False):
            x = np.stack(data[arm+"_"+state]).reshape(3,-1,731,9)
            if single:
                return x[:,0]
            if x.shape[1]!=3:
                raise ValueError(arm)
            return x.mean(1)
        for name in p.MODELS:
            def add(label,v,n=3,interval=True):
                stats.report(rows,v,stats.KEYS,dict(model=name,state=state,contrast=label,seeds=n),
                             intervals=interval)
            net,tree,bl = [values(k) for k in (name+"_net","tree",name+"_blend")]
            for label,x in (("tree",tree),("net",net),("blend",bl)):
                add(label,x,interval=False)
            add("blend_minus_net",stats.difference(bl,net))
            add("blend_minus_tree",stats.difference(bl,tree))
            both,fix,glob,ctrl = [values(name+"_"+k,True) for k in ("blend","fixed","global","control")]
            add("rolling_given_local",stats.difference(both,fix),1)
            add("local_given_rolling",stats.difference(both,glob),1)
            add("interaction",stats.difference(stats.difference(both,fix),stats.difference(glob,ctrl)),1)
    ca.write_csv(DEST/"states.csv",rows)
    dump(DEST/"source.json",dict(**info,archives=ca.EXPECTED,
         panels={f.name:ca.digest(f) for f,_ in result},
         masks={r:ca.digest(DEST/f"{r}_mask.npz") for r in ca.REGIONS}))
    print("complete",len(rows))


if __name__=="__main__":
    main()
