"""Compare the predispatch channel, explicit reference and truncation without conflating them."""
import json
import time
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from scripts.ae_v4 import panels as p
from scripts.ae_v5 import stats, states
from scripts.ae_v5.common import ARCH, SEED, V4, ca, config, OUT, dump, provenance

DEST = OUT / "anchor"
ARMS = ("noprice","compress","uncapped","bounded")
DIFF = [("compress","noprice"),("bounded","compress"),("bounded","uncapped"),
        ("uncapped","compress"),("bounded","noprice")]


def worker(args):
    r,m,path = args
    with np.load(OUT/"states"/f"{r}_mask.npz") as z:
        masks = {k:(z[k][:,None] if z[k].ndim==1 else z[k]) for k in
                ("all","wide","narrow","excess","inside","bad_price","actual","prior","false_alarm")}
    with np.load(path) as ar:
        o,y = ca.read_timeline(ar)
        tree = ca.forecast(ar,24,SEED)
        archive = ca.forecast(ar,p.MODELS[m][0],SEED)
    tables = {}
    for arm in ARMS:
        root = V4 if arm=="compress" else OUT
        if arm=="bounded":
            n = archive
        else:
            spec = json.loads((root/"fits"/f"{r}_{m}_{arm}.json").read_text())["spec"]
            params = config(m)
            if arm=="uncapped":
                params["c_pd"] = 1e12
            else:
                params["gamma_pd"] = 0.
            if params!=spec["transform"]:
                raise ValueError((params,spec))
            if arm=="compress":
                architecture = spec["architecture"]
            n = states.prior_fit(root,r,m,arm,o,y)
        for channel, q in (("network",n),("blend",p.aci(.5*(tree+n),y,o))):
            v = stats.metrics(q,y)
            for key, mask in masks.items():
                tables[f"{channel}_{arm}_{key}"] = stats.masked(v,mask)
            if channel=="blend":
                tables[f"{channel}_{arm}_cash"] = stats.daily(p.dispatch(q[::24],y[::24]))
    # Exact equality of architecture parameters for all newly trained arms.
    input_hash = ca.digest(V4/f"{r}.npz")
    for arm in ("noprice","uncapped"):
        spec = json.loads((OUT/"fits"/f"{r}_{m}_{arm}.json").read_text())["spec"]
        if spec["architecture"]!=architecture or spec["input_hash"]!=input_hash:
            raise ValueError("Unmatched architecture or sample")
    f = DEST/f"{r}_{m}.npz"
    np.savez_compressed(f,**tables)
    print("verified",r,m,flush=True)
    return f


def main(wait):
    DEST.mkdir(exist_ok=True)
    info = provenance(__file__,stats.__file__,states.__file__)
    paths = ca.inputs(ARCH)
    jobs = [(r,m,paths[r]) for m in p.MODELS for r in ca.REGIONS]
    todo = list(jobs)
    with ProcessPoolExecutor(4) as pool:
        results = []
        deadline = time.monotonic()+7200
        while todo:
            for job in todo[:]:
                r,m,_ = job
                if all((OUT/"fits"/f"{r}_{m}_{a}.json").exists() for a in ["noprice","uncapped"]):
                    results.append(pool.submit(worker,job))
                    todo.remove(job)
            if todo:
                if not wait or time.monotonic()>deadline:
                    raise RuntimeError(f"Outstanding fits {todo}")
                time.sleep(10)
        files = [f.result() for f in results]
    rows, cash = [], []
    strata = []
    for m in p.MODELS:
        collected = {}
        for r in ca.REGIONS:
            with np.load(DEST/f"{r}_{m}.npz") as z:
                for k in z.files:
                    collected.setdefault(k,[]).append(z[k])
        data = {k:np.stack(v) for k,v in collected.items()}
        for channel in ("network","blend"):
            tag = f"{channel}_bounded_"
            for key in data:
                if not key.startswith(tag):
                    continue
                g = key[len(tag):]
                def values(a):
                    return data[f"{channel}_{a}_{g}"]
                money = g=="cash"
                keys = p.CASH if money else stats.KEYS
                count = data[key][:,:,0]
                for r,c in zip(ca.REGIONS,count):
                    strata.append(dict(region=r,model=m,channel=channel,group=g,
                                        pairs=int(c.sum()),days=int((c>0).sum())))
                def report(v,a,b,interval):
                    stats.report(cash if money else rows,v,keys,
                                 dict(model=m,channel=channel,group=g,arm=a,vs=b),
                                 intervals=interval)
                for a in ARMS:
                    report(values(a),a,"level",False)
                for a,b in DIFF:
                    report(stats.difference(values(a),values(b)),a,b,(count>0).sum(axis=1).min()>=50)
    ca.write_csv(DEST/"effects.csv",rows)
    ca.write_csv(DEST/"money.csv",cash)
    ca.write_csv(DEST/"counts.csv",strata)
    dump(DEST/"source.json",dict(**info,archives=ca.EXPECTED,panels={f.name:ca.digest(f) for f in files},
        training=ca.digest(OUT/"fit_source.json"),strata=ca.digest(OUT/"states/source.json")))
    print("complete",len(rows),len(cash))


if __name__=="__main__":
    main("--wait" in sys.argv)
