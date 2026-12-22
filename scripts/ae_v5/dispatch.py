"""Factor the operating policy, not realized prices. No re-optimization of lambda."""
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import json
import numpy as np

from scripts.ae_v4 import panels as p
from scripts.ae_v5.common import ca, ARCH, MODELS, V4, OUT, dump, provenance
from scripts.ae_v5 import stats
from scripts.ae_v5.stats import daily, report

DEST = OUT / "dispatch"
KEYS = p.CASH + ["buy_hours", "sell_hours", "peak_charge", "peak_purchases"]
COMP = {1:"center", 2:"upper", 4:"lower"}


def mix(tree, blend, code):
    # Only the median and two positive offsets enter the policy.
    m = (blend if code & 1 else tree)[...,2]
    upper = blend if code & 2 else tree
    lower = blend if code & 4 else tree
    return m, upper[...,3]-upper[...,2], lower[...,2]-lower[...,1]


def simulate(y, components, risk=.25):
    m, u, l = components
    if min(u.min(), l.min()) < 0:
        raise ValueError("Crossed quantiles")
    bp, sp = m + risk*u, m - risk*l
    # Forward objective and realized trades are checked against the V4 solver below.
    grid = np.arange(2.,18.25,.5)
    diff = grid[None,:]-grid[:,None]
    c = np.maximum(diff,0)/.92
    d = np.maximum(-diff,0)*.92
    bad = (c>10)|(d>10)
    v = np.full((len(y),33),-np.inf)
    v[:,16] = 0
    policy = np.empty((24,len(y),33),np.int8)
    for h in range(23,-1,-1):
        a = (sp[:,h,None,None]-5)*d - bp[:,h,None,None]*c + v[:,None,:]
        a[:,bad] = -np.inf
        policy[h] = a.argmax(-1)
        v = a.max(-1)
    state = np.full((len(y),25),16)
    for h in range(24):
        state[:,h+1] = policy[h,np.arange(len(y)),state[:,h]]
    if not np.all(state[:,24]==16):
        raise ValueError("Terminal charge")
    delta = np.diff(grid[state],axis=1)
    buy, sell = np.maximum(delta,0)/.92, np.maximum(-delta,0)*.92
    if max(buy.max(),sell.max())>10 or (buy*sell).any():
        raise ValueError("Infeasible power")
    np.testing.assert_allclose((sell*(sp-5)-buy*bp).sum(1),v[:,16],atol=1e-7)
    sale, purchase, wear = (y*sell).sum(1), (y*buy).sum(1), 5*sell.sum(1)
    net = sale-purchase-wear
    high = y >= 300
    peak = (y*sell*high).sum(1)
    factor = .0365
    result = np.column_stack([net*factor,purchase*factor,sale*factor,wear*factor,
              100*(net<0),buy.sum(1),sell.sum(1),(sell*high).sum(1),peak*factor,
              (sale-peak)*factor,(buy>0).sum(1),(sell>0).sum(1),(buy*high).sum(1),
              (buy*high*y).sum(1)*factor])
    return result, np.stack([buy,sell,y*buy*factor,y*sell*factor],axis=2)


def split(vals):
    """All orderings and non-additive terms relative to the all-tree plan."""
    shap = {j:np.zeros_like(vals[0]) for j in COMP}
    for perm in permutations(COMP):
        mask = 0
        for bit in perm:
            shap[bit] += (vals[mask|bit]-vals[mask])/6
            mask |= bit
    np.testing.assert_allclose(sum(shap.values()), vals[7]-vals[0], atol=1e-8)
    effects = {}
    for mask in range(1,8):
        effects[mask] = vals[mask]-vals[0]-sum(v for j,v in effects.items() if j&mask==j)
    np.testing.assert_allclose(sum(effects.values()),vals[7]-vals[0],atol=1e-8)
    return {**{f"shap_{COMP[b]}":v for b,v in shap.items()},
            **{f"effect_{i}":v for i,v in effects.items()}, "total":vals[7]-vals[0]}


def worker(job):
    region, seed, path = job
    out = {}
    with np.load(path) as ar, np.load(V4/"economics"/f"{region}_{seed}.npz") as prior:
        o,y = ca.read_timeline(ar)
        tree = ca.forecast(ar,25,seed)
        raw = ca.forecast(ar,24,seed)
        for model, (_, number) in p.MODELS.items():
            blend = ca.forecast(ar,number,seed)
            for hour in (0,4):
                sl = slice(hour,None,24)
                yy, t, q = y[sl], tree[sl], blend[sl]
                np.testing.assert_equal(len(yy),731 if hour==0 else 730)
                values, trade = {}, {}
                key = f"{model}_{hour}_"
                for code in range(8):
                    values[code], trade[code] = simulate(yy,mix(t,q,code))
                    out[key+f"plan_{code}"] = values[code]
                if hour == 0:
                    for idx, source in ((0,"tree"), (7,model)):
                        np.testing.assert_allclose(values[idx][:,:10],prior["base__"+source],
                                                   rtol=1e-9,atol=1e-7)
                else:
                    for idx, source in ((0,t),(7,q)):
                        np.testing.assert_allclose(values[idx][:,:10],p.dispatch(source,yy),
                                                   rtol=1e-9,atol=1e-7)
                for k, d in split(values).items():
                    out[key+k] = d
                for k,d in split(trade).items():
                    if k.startswith("shap") or k=="total":
                        out[key+"hours_"+k] = d.mean(0)
                out[key+"vs_raw"] = values[7]-simulate(yy,mix(raw[sl],q,0))[0]
                out[key+"median"] = simulate(yy,mix(t,q,7),0)[0]-simulate(yy,mix(t,q,0),0)[0]
                out[key+"rule_interaction"] = out[key+"total"] - out[key+"median"]
                high = yy>=300
                for tag, pred in (("tree",t),("blend",q)):
                    out[key+"high_"+tag] = stats.masked(stats.metrics(pred,yy),high,1)
            out[model+"_paired_shift"] = out[model+"_4_total"] - out[model+"_0_total"][:-1]
            out[model+"_paired_zero"] = out[model+"_0_total"][:-1]
    dest = DEST / f"{region}_{seed}.npz"
    np.savez_compressed(dest,**out)
    print(region,seed,"cash, clock and endpoint checks passed",flush=True)
    return dest


def main():
    DEST.mkdir(exist_ok=True)
    source = provenance(__file__,stats.__file__)
    paths = ca.inputs(ARCH)
    source.update(archives=ca.EXPECTED)
    jobs = [(r,s,paths[r]) for r in ca.REGIONS for s in ca.SEEDS]
    with ProcessPoolExecutor(5) as pool:
        files = list(pool.map(worker,jobs))
    data = {}
    for f in files:
        with np.load(f) as z:
            for k in z.files:
                data.setdefault(k,[]).append(z[k])
    rows, hours, high = [], [], []
    for key, parts in data.items():
        a = np.stack(parts).reshape(3,3,*parts[0].shape).mean(1)
        model, hour, name = key.split("_",2)
        fields = dict(model=model,clock=hour,contrast=name)
        if name.startswith("hours_"):
            for r, rr in zip([*ca.REGIONS,"mean"], [*a,a.mean(0)]):
                for h, v in enumerate(rr):
                    hours.append(dict(**fields,region=r,local_hour=(h+int(hour))%24,
                                   **dict(zip(("buy","sell","purchases","sales"),v))))
        elif name.startswith("high_"):
            report(high,a,stats.KEYS,fields,intervals=False)
        else:
            report(rows,np.stack([daily(v) for v in a]),KEYS,fields,
                   intervals=not name.startswith("plan_"))
    ca.write_csv(DEST/"effects.csv",rows)
    ca.write_csv(DEST/"hours.csv",hours)
    ca.write_csv(DEST/"high.csv",high)
    source.update(panels={f.name:ca.digest(f) for f in files})
    dump(DEST/"source.json",source)
    print("complete",len(rows),len(hours),len(high))


if __name__=="__main__":
    main()
