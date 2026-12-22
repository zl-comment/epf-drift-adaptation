"""Post hoc benchmark using only DA price plus lagged zonal price differences."""
import json
import numpy as np
from scripts.ae_v5 import nyiso as ny, feedback, stats
from scripts.ae_v5.common import ca, dump, provenance


def main():
    dest = ny.DEST
    cases = {}
    for zone in range(3):
        d,x,y,p,tr,ev = ny.data(zone)
        d,y,p = d[ev],y[ev],p[ev]
        offset = d-(ny.TEST-ny.START).days
        mask = offset>=0
        def benchmark(obs):
            spread = obs-p
            pred = []
            for j in np.flatnonzero(mask):
                past = np.flatnonzero(d<=d[j]-2)[-28:]
                if len(past)!=28:
                    raise ValueError("Insufficient previous delivery days")
                pred.append(p[j,:,None]+np.quantile(spread[past],ca.TAU,axis=0).T)
            return np.stack(pred)
        base = benchmark(y)
        changed = y.copy()
        changed[offset>=120] -= 10000
        np.testing.assert_array_equal(base[offset[mask]<122],benchmark(changed)[offset[mask]<122])
        def load(key):
            file = dest/(key+".npz")
            if ca.digest(file)!=json.loads(file.with_suffix(".json").read_text())["sha256"]:
                raise ValueError(key)
            with np.load(file) as data:
                np.testing.assert_array_equal(data["days"],d)
                return data["q"].astype(float)
        def score(q):
            a = np.zeros((366,1+len(stats.KEYS)))
            a[offset[mask]] = stats.masked(stats.metrics(q,y[mask]),np.ones_like(y[mask],bool),1)
            return a
        cases.setdefault("da_28",[]).append(score(base))
        tree = load(f"tree_{zone}")
        cases.setdefault("tree",[]).append(score(feedback.replay(tree,y,d*ny.DAY,delay=48)[mask]))
        for arm in ["anchor","local"]:
            paths = []
            for seed in ca.SEEDS:
                raw = .5*(tree+load(f"net_{zone}_{seed}_{arm}"))
                q = feedback.replay(raw,y,d*ny.DAY,delay=48)[mask]
                paths.append(score(q))
            cases.setdefault("blend_"+arm,[]).append(np.mean(paths,0))
    rows = []
    for name,values in cases.items():
        v = np.stack(values)
        if name=="da_28":
            stats.report(rows,v,stats.KEYS,dict(model=name,vs="level"),ny.ZONES,False)
        else:
            stats.report(rows,stats.difference(v,np.stack(cases["da_28"])),stats.KEYS,
                         dict(model=name,vs="da_28"),ny.ZONES)
    ca.write_csv(dest/"spread.csv",rows)
    dump(dest/"spread_source.json",provenance(__file__,stats.__file__,ny.__file__,feedback.__file__,
                                               dest/"source.json"))
    print("complete",len(rows))


if __name__=="__main__":
    main()
