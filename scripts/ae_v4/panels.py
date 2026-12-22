"""Prepare chronological, matched forecast/dispatch panels without refitting or tuning."""
import os
from pathlib import Path
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.ae_revision import calibration as ca, storage as st

sys.path.insert(0, str(ca.CALIBRATOR.parent))
from online_calibrator import calibrate_trajectory_ls_aci

ROOT = Path(__file__).resolve().parents[2]
OLD = Path(os.environ["AE_INPUT"])
ARCH = OLD/"verified/archive"
DATA = OLD/"verified/data"
OUT = ROOT.parent/"out"
MODELS = {"dlinear": (11,27), "full": (13,28), "patchtst": (12,29)}
NAMES = list(MODELS)
DAYS = np.arange(0, ca.N, 24)
METRICS = ["qs","mae","p90","p95","c80","w80","low","high","c90","l90","h90"]
CASH = ["annual","purchases","sales","wear","loss_pct","charge","discharge","peak_discharge",
        "peak_sales","other_sales"]
GRIDS = {"base":(20,.92,5),"10MWh":(10,.92,5),"40MWh":(40,.92,5),
         "eff88":(20,.88,5),"eff96":(20,.96,5),"cost0":(20,.92,0),"cost10":(20,.92,10)}


def record(folder):
    files = [*Path(__file__).parent.glob("*.py"),Path(ca.__file__),Path(st.__file__),ca.CALIBRATOR]
    folder.mkdir(exist_ok=True,parents=True)
    info=ca.provenance()
    info.update(sources_sha256={str(p.relative_to(ROOT)):ca.digest(p) for p in sorted(files)},
                base_commit="33fcfa4f350695361ddc7e9ac72d202afba2dd98",
                protocol_branch="research/ae-v4-validation-20261222",
                inputs={p.name:ca.digest(p) for p in sorted((DATA/"aemo_exogenous").glob("*_predispatch.npz"))},
                manifest=ca.digest(OLD/"repo/data/manifest_sha256.json"))
    ca.write_json(folder/"source.json",info)
    return ca.inputs(ARCH)


def predispatch(r,o):
    with np.load(DATA/"aemo_exogenous"/f"{r.lower()}_predispatch.npz") as z:
        idx=np.searchsorted(z["forecast_origin_unix"],o)
        np.testing.assert_array_equal(z["forecast_origin_unix"][idx],o)
        p=z["predispatch_rrp"][idx].astype(float)
        valid=z["predispatch_covered"][idx]==1
        stamps=z["source_last_changed_unix"][idx]
        if np.any(valid.any(1) & ((stamps>o)|(stamps<=0))) or not np.isfinite(p[valid]).all():
            raise ValueError("Invalid vintage")
    return p,valid


def aci(q,y,o):
    return calibrate_trajectory_ls_aci(q,y,o,**ca.COMMON,**ca.ACI)[0]


def add(table,key,q,y,mask=None,lead=False):
    if not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any():
        raise ValueError(key)
    d = y[...,None]-q
    loss=np.maximum(ca.TAU*d,(ca.TAU-1)*d)
    low,high=d[...,1]<0,d[...,3]>0
    below,above=d[...,0]<0,d[...,4]>0
    col=[2*loss.mean(2),abs(d[...,2]),loss[...,3],loss[...,4],
         100*~(low|high),q[...,3]-q[...,1],100*low,100*high,100*~(below|above),100*below,100*above]
    masks={"all":np.ones_like(y,dtype=bool),"actual":y>=300}
    if mask is not None:
        masks["prior"]=mask
    for group,m in masks.items():
        values=np.stack([m.sum(1)]+[(v*m).sum(1) for v in col],1)
        table[key+"__"+group]=np.add.reduceat(values,DAYS,axis=0)
    if lead:
        table[key+"__lead"]=np.stack([v.mean(0) for v in col],1)


def blend(q,t,w=.5):
    return (1-w)*q+w*t


def frozen(item):
    r,s,path,folder=item
    with np.load(path) as z:
        o,y=ca.read_timeline(z)
        p,valid=predispatch(r,o)
        prior=valid & (p>=300)
        tab={"check":np.array([valid.sum(),prior.sum(),(y>=300).sum(),(prior & (y>=300)).sum()])}
        t=ca.forecast(z,24,s)
        tc=aci(t,y,o)
        add(tab,"tree",ca.forecast(z,25,s),y,prior,True)
        add(tab,"cold",tc,y,lead=True)
        for name,(a,b) in MODELS.items():
            n=ca.forecast(z,a,s)
            add(tab,name,ca.forecast(z,b,s),y,prior,True)
            q=blend(n,t)
            if name=="full":
                np.testing.assert_allclose(q,ca.forecast(z,26,s),atol=1e-5,rtol=2e-6)
            add(tab,name+"_raw",q,y)
            _,_,sym,ls,loc=ca.calibrated(q,y,o)
            for method,qq in (("sym",sym),("50",ls),("loc",loc)):
                add(tab,name+"_"+method,qq,y,lead=True)
            nc=aci(n,y,o)
            add(tab,name+"_first",blend(nc,tc),y,lead=True)
            for w in (0,25,65,75,85):
                pred=nc if w==0 else aci(blend(n,t,w/100),y,o)
                add(tab,name+f"_{w}",pred,y)
            print(r,s,name,flush=True)
        np.savez_compressed(folder/f"{r}_{s}.npz",**tab)


def market(r,o,y):
    # For a midnight decision the preceding 28 midnight paths are fully settled.
    # Matching by lead and issue hour avoids pooling different intraday vintages.
    days=o[DAYS]
    prior=days[0]-86400*np.arange(28,0,-1)
    all_days=np.r_[prior,days]
    p,valid=predispatch(r,all_days)
    if not valid.all():
        raise ValueError("Incomplete midnight paths; require explicit missing value protocol")
    import csv
    from datetime import datetime
    with (DATA/"aemo_nem"/f"{r.lower()}_hourly.csv").open() as f:
        actual={int(datetime.fromisoformat(row["delivery_start_aest"]).timestamp()):
                (float(row["rrp_aud_per_mwh"]),int(datetime.fromisoformat(row["available_at_aest"]).timestamp()))
                for row in csv.DictReader(f)}
    hourly=all_days[:,None]+3600*np.arange(24)
    obs=np.array([[actual[u] for u in row] for row in hourly])
    if (obs[:-1,:,1]>all_days[1:,None]).any():
        raise ValueError("Immature historical price")
    np.testing.assert_allclose(obs[28:,:,0],y[DAYS],atol=1e-3,rtol=1e-6)
    def estimate(a):
        err=a-p
        return np.stack([p[i,:,None]+np.quantile(err[i-28:i],ca.TAU,axis=0).T
                         for i in range(28,len(p))])
    corrected=estimate(obs[...,0])
    altered=obs[...,0].copy()
    altered[28+400:]+=25000
    np.testing.assert_array_equal(corrected[:401],estimate(altered)[:401])
    return np.repeat(p[28:,:,None],5,axis=2),corrected


def dispatch(q,y,risk=.25,grid="base"):
    cap,eff,cost=GRIDS[grid]
    # 0.5 MWh grid, 10% to 90%, initial and terminal energy 50%.
    energy=np.arange(cap*.1,cap*.9+.25,.5)
    start=len(energy)//2
    step=energy[None,:]-energy[:,None]
    c,d=step.clip(min=0)/eff,(-step).clip(min=0)*eff
    feasible=(c<=10)&(d<=10)
    buy=q[...,2]+risk*(q[...,3]-q[...,2])
    sell=q[...,2]-risk*(q[...,2]-q[...,1])
    if (buy<sell).any() or not np.isfinite(q).all():
        raise ValueError("Bad decision inputs")
    n=len(y)
    value=np.full((n,len(energy)),-np.inf)
    value[:,start]=0.
    action=np.empty((24,n,len(energy)),dtype=np.uint8)
    for h in reversed(range(24)):
        a=(sell[:,h,None,None]-cost)*d-buy[:,h,None,None]*c+value[:,None,:]
        a[:,~feasible]=-np.inf
        action[h]=a.argmax(2)
        value=np.take_along_axis(a,action[h,:,:,None],axis=2)[...,0]
    state=np.full((n,25),start,dtype=int)
    for h in range(24):
        state[:,h+1]=action[h,np.arange(n),state[:,h]]
    delta=np.diff(energy[state],axis=1)
    charge=delta.clip(min=0)/eff
    dis=(-delta).clip(min=0)*eff
    if (state[:,-1]!=start).any() or max(charge.max(),dis.max())>10 or (value[:,start]<-1e-8).any():
        raise ValueError("Infeasible schedule")
    np.testing.assert_allclose(((sell-cost)*dis-buy*charge).sum(1),value[:,start],atol=1e-7)
    sales=(y*dis).sum(1)
    peak=(y>=300)*dis
    ps=(y*peak).sum(1)
    purchases=(y*charge).sum(1)
    wear=cost*dis.sum(1)
    net=sales-purchases-wear
    f=365/10000
    return np.column_stack([net*f,purchases*f,sales*f,wear*f,100*(net<0),charge.sum(1),
                            dis.sum(1),peak.sum(1),ps*f,(sales-ps)*f])


def economics(item):
    r,s,path,folder=item
    with np.load(path) as z:
        o,y=ca.read_timeline(z)
        direct,corrected=market(r,o,y)
        data={"aemo":direct,"adjusted":corrected,"raw":ca.forecast(z,24,s)[DAYS],
              "tree":ca.forecast(z,25,s)[DAYS],
              **{name:ca.forecast(z,b,s)[DAYS] for name,(_,b) in MODELS.items()}}
        with np.load(OLD/"out/storage/storage_dispatch.npz") as hist:
            historical=hist["net_AUD"][ca.REGIONS.index(r),ca.SEEDS.index(s)]
        tab={}
        for grid in GRIDS:
            for name,q in data.items():
                for risk in ([0.,.25] if grid=="base" and name!="aemo" else [.25]):
                    key=grid+"__"+name+("_median" if not risk else "")
                    result=dispatch(q,y[DAYS],risk,grid)
                    if name not in ("aemo","adjusted") and grid=="base":
                        code={"tree":25,"raw":24,**{a:b for a,(_,b) in MODELS.items()}}[name]
                        ref=historical[st.LABELS.index(f"{code}@{risk:g}")]
                        np.testing.assert_allclose(result[:,0],ref*.0365,atol=1e-7)
                    tab[key]=result
        np.savez_compressed(folder/f"{r}_{s}.npz",**tab)
        print("verified",r,s,flush=True)


def fitted(item):
    r,s,path,folder=item
    def read(m,a):
        file=OUT/"fits"/f"{r}_{m}_{a}.npz"
        meta=json.loads(file.with_suffix(".json").read_text())
        if meta["sha256"]!=ca.digest(file) or meta["spec"]["seed"]!=s:
            raise ValueError(file)
        with np.load(file) as z:
            np.testing.assert_array_equal(z["origin_unix"],o)
            np.testing.assert_allclose(z["actual"],y,atol=1e-5,rtol=0)
            return z["quantiles"].astype(float)
    with np.load(path) as z:
        o,y=ca.read_timeline(z)
        t=ca.forecast(z,24,s)
        f=read("lightgbm","global")
        tab={}
        def compare(label,q):
            add(tab,label,q,y)
            tab[label+"__cash"]=dispatch(q[DAYS],y[DAYS])
        for kind,tree in (("fixed",f),("roll",t)):
            compare(kind,aci(tree,y,o))
        for name,(a,_) in MODELS.items():
            for arm in ("global","plain","anchor","compress","both"):
                n=(ca.forecast(z,a,s) if arm=="both" else
                   ca.forecast(z,10,s) if arm=="global" and name=="full" else read(name,arm))
                key=name+"_"+arm
                compare(key+"_net",n)
                compare(key+"_roll",aci(blend(n,t),y,o))
                if arm in ("global","both"):
                    compare(key+"_fixed",aci(blend(n,f),y,o))
            print(r,name,flush=True)
        np.savez_compressed(folder/f"{r}_{s}.npz",**tab)


def main(mode):
    folder=OUT/mode
    paths=record(folder)
    worker={"frozen":frozen,"economics":economics,"fitted":fitted}[mode]
    seeds=ca.SEEDS if mode!="fitted" else ca.SEEDS[:1]
    jobs=[(r,s,paths[r],folder) for r in ca.REGIONS for s in seeds]
    with ProcessPoolExecutor(min(6,len(jobs))) as pool:
        list(pool.map(worker,jobs))
    print("finished",mode,len(jobs),flush=True)


if __name__=="__main__":
    main(sys.argv[1])
