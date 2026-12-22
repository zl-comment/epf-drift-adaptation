"""Inspect a single chronological extension after all three regional runs finish."""
from pathlib import Path
import json
import numpy as np
from .extend import WORK, END, FROM, EX
from .panels import record, aci, blend, MODELS, dispatch, ca

DIR=WORK/"forecast"


def load(name):
    p=DIR/(name+".npz")
    if ca.digest(p)!=json.loads(p.with_suffix(".json").read_text())["sha256"]:
        raise ValueError(p)
    with np.load(p) as z:
        return z["quantiles"]


def evaluate(reg,path):
    with np.load(DIR/f"{reg}_ev.npz") as z:
        o,y=z["origin"],z["actual"].astype(float)
    np.testing.assert_array_equal(o,np.arange(FROM,END-23*3600,3600))
    count=len(json.loads((DIR/(reg+"_setup.json")).read_text())["refits"])
    tree=np.concatenate([load(f"{reg}_{j}") for j in range(count)])
    with np.load(EX/f"{reg.lower()}_predispatch.npz") as z:
        k=np.searchsorted(z["forecast_origin_unix"],o[::24])
        np.testing.assert_array_equal(z["forecast_origin_unix"][k],o[::24])
        if not (z["predispatch_covered"][k]==1).all():
            raise ValueError("Incomplete AEMO benchmark")
        px=z["predispatch_rrp"][k].astype(float)
    aemo=dispatch(np.repeat(px[...,None],5,axis=2),y[::24],risk=0)
    history={}
    with np.load(path) as z:
        o0,y0=ca.read_timeline(z)
        t0=ca.forecast(z,24,2026)
        history["tree"]=np.concatenate([t0,tree])
        for name,(a,b) in MODELS.items():
            net=np.concatenate([ca.forecast(z,a,2026),load(reg+"_"+name)])
            history[name]=blend(net,history["tree"])
    origin=np.r_[o0,o]
    truth=np.concatenate([y0,y])
    out={}
    daily={}
    for name,p in history.items():
        q=aci(p,truth,origin)[-len(o):]
        e=y[...,None]-q
        pin=np.maximum(ca.TAU*e,(ca.TAU-1)*e)
        hit=(e[...,1]>=0)&(e[...,3]<=0)
        width=q[...,3]-q[...,1]
        mask=y>=300
        econ=dispatch(q[::24],y[::24])
        out[name]=dict(qs=2*pin.mean(),mae=abs(e[...,2]).mean(),p90=pin[...,3].mean(),
                   p95=pin[...,4].mean(),coverage=100*hit.mean(),width=width.mean(),
                   high_n=int(mask.sum()),high_hours=int(mask[::24].sum()),
                   high_cov=100*hit[mask].mean() if mask.any() else None,
                   high_width=width[mask].mean() if mask.any() else None,
                   daily=econ[:,0].mean()/.0365,loss=econ[:,4].mean(),aemo=aemo[:,0].mean()/.0365)
        np.savez_compressed(DIR/f"final_{reg}_{name}.npz",q=q,origin=o,y=y,cash=econ,aemo=aemo)
        metrics=np.column_stack([2*pin.mean((1,2)),abs(e[...,2]).mean(1),
                    pin[...,3].mean(1),pin[...,4].mean(1),100*hit.mean(1)])
        daily[name]=np.column_stack([np.add.reduceat(metrics,np.arange(0,len(o),24),axis=0),
                                    econ[:,0]/.0365,econ[:,4],aemo[:,0]/.0365])
    return out,daily


def main():
    dest=WORK/"result"
    paths=record(dest)
    result={r:evaluate(r,p) for r,p in paths.items()}
    regional={r:v[0] for r,v in result.items()}
    ca.write_json(dest/"regional.json",regional)
    macro={name:{k:float(np.mean(a)) if None not in (a:=[regional[r][name][k] for r in ca.REGIONS]) else None
                 for k in regional["NSW1"][name]} for name in ("tree",*MODELS)}
    ca.write_json(dest/"values.json",macro)
    paired=[]
    for days in (7,14):
        starts,w,n=ca.resample(90,days)
        den=w@np.add.reduceat(np.r_[np.full(89,24),1],starts)
        sample={}
        for name in macro:
            daily=np.mean([v[1][name] for v in result.values()],axis=0)
            sample[name]=w@np.add.reduceat(daily,starts,axis=0)
            sample[name][:,:5]/=den[:,None]
            sample[name][:,5:]/=n[:,None]
        for name in MODELS:
            for col,key in enumerate(("qs","mae","p90","p95","coverage","daily","loss")):
                paired.append(dict(days=days,metric=key,model=name,
                     **ca.interval(macro[name][key]-macro["tree"][key],
                                  sample[name][:,col]-sample["tree"][:,col])))
    ca.write_csv(dest/"paired.csv",paired)
    ca.write_json(dest/"prediction_sha.json",{p.name:ca.digest(p) for p in DIR.glob("*.npz")})
    print("Q1 validated",flush=True)


if __name__=="__main__":
    main()
