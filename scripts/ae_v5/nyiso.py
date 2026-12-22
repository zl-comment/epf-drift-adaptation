"""New York transfer experiment. Clock expressed in local calendar days, not UTC."""
import csv
from datetime import date, timedelta
import io
import json
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import numpy as np

from scripts.ae_v5.common import ca, ARCH, OUT, dump, config, provenance
from scripts.ae_v5 import feedback, stats

ZONES = ("N.Y.C.", "NORTH", "WEST")
INPUT = OUT.parent / "nyiso"
DEST = OUT / "nyiso"
DAY = 86400
START = date(2019,1,1)
WARM = date(2023,7,1)
TEST = date(2024,1,1)
R1 = ARCH/"frozen_configs/route1_selection_frozen_20261204.json"


def prices():
    files = json.loads((INPUT/"manifest.json").read_text())
    if len(files) != 144:
        raise ValueError("Missing months")
    series = {k:{} for k in ("damlbmp","rtlbmp")}
    for name, specs in files.items():
        if ca.digest(INPUT/name) != specs["sha256"]:
            raise ValueError(name)
        kind = name[8:].split("_")[0]
        with ZipFile(INPUT/name) as ar:
            for daily in ar.namelist():
                when = date(int(daily[:4]),int(daily[4:6]),int(daily[6:8]))
                reader = csv.reader(io.StringIO(ar.read(daily).decode("utf-8-sig")))
                header = next(reader)
                if "LBMP" not in header[3]:
                    raise ValueError(header)
                cells = {z:[] for z in ZONES}
                for row in reader:
                    if not row or row[1] not in cells:
                        continue
                    if row[0][:10] != when.strftime("%m/%d/%Y"):
                        raise ValueError((daily,row[0]))
                    cells[row[1]].append((int(row[0][11:13]),float(row[3])))
                h = [t[0] for t in cells[ZONES[0]]]
                if len(h) not in (23,24,25) or h!=sorted(h) or when in series[kind]:
                    raise ValueError((when,h))
                if len(h)==24 and h != list(range(24)):
                    raise ValueError((when,h))
                if not all([x[0] for x in cells[z]]==h for z in ZONES):
                    raise ValueError("Zone grid mismatch")
                val = np.array([[x[1] for x in cells[z]] for z in ZONES])
                if not np.isfinite(val).all():
                    raise ValueError("Non-finite prices")
                series[kind][when]=(h,val)
    total = (date(2025,1,1)-START).days
    calendar = [START+timedelta(days=i) for i in range(total)]
    for s in series.values():
        if set(s)!=set(calendar):
            raise ValueError("Incomplete day grid")
    da, rt = series["damlbmp"], series["rtlbmp"]
    lengths = [len(rt[d][0]) for d in calendar]
    if lengths.count(23)!=6 or lengths.count(25)!=6:
        raise ValueError("Unexpected DST days")
    records = np.concatenate([rt[d][1] for d in calendar],axis=1)
    stop = np.r_[0, np.cumsum(lengths)]
    keep, ys, refs, hist = [],[],[],[]
    for i, day in enumerate(calendar):
        if da[day][0]!=rt[day][0]:
            raise ValueError(f"DA vs RT {day}")
        if i<4 or lengths[i]!=24:
            continue
        # At day d, exclude all RT records from d-1 and later. DST histories
        # retain actual elapsed hours, in the order in the hourly archive.
        k = stop[i-1]
        hist.append(records[:,k-72:k])
        keep.append(i)
        ys.append(rt[day][1])
        refs.append(da[day][1])
    np.savez_compressed(DEST/"inputs.npz", days=np.array(keep),
                        history=np.stack(hist,1),price=np.stack(ys,1),da=np.stack(refs,1))
    return [d.isoformat() for d,n in zip(calendar,lengths) if n!=24]


def data(i):
    with np.load(DEST/"inputs.npz") as a:
        d, x, y, p = a["days"], a["history"][i], a["price"][i], a["da"][i]
    train = d < (date(2023,1,1)-START).days
    ev = d >= (WARM-START).days
    return d,x,y,p,train,ev


def net(job):
    from forecasting.aligned_inputs import AlignedSplit
    from forecasting.drift_adaptation import fit_neural_route3
    import torch
    gpu, jobs = job
    torch.set_num_threads(1)
    torch.cuda.set_device(gpu)
    for i,s,arm in jobs:
        d,x,y,p,tr,ev = data(i)
        mu, sd = y[tr].mean(),y[tr].std()
        mpd, spd = p[tr].mean(),p[tr].std()
        def part(mask, role):
            n = int(mask.sum())
            o = d[mask]*DAY
            inputs = dict(history_values=((x[mask]-mu)/sd).astype("f")[...,None],
                          history_calendar=np.empty((n,72,0),"f"), origin_context=np.empty((n,0),"f"),
                          future_exogenous=((p[mask]-mpd)/spd).astype("f")[...,None])
            for k in ("ctf_exogenous","future_calendar","quantile_exogenous"):
                inputs[k] = np.empty((n,24,0),"f")
            yy = y[mask] if role!="external" else np.zeros((n,24))
            return AlignedSplit(inputs=inputs,actual=yy,target=((yy-mu)/sd).astype("f"),
                  origin_unix=o,target_time_unix=o[:,None]+np.arange(24)*3600,
                  metadata=dict(split=role,price_transform="identity",target_mean=mu,target_std=sd,
                                standardization="train_zscore",predispatch_rrp_index=0,
                                predispatch_rrp_mean=mpd,predispatch_rrp_std=spd))
        # Only already settled outcomes enter early stopping before the warm-up.
        valid = (~tr)&(~ev)&(d<d[ev].min()-1)
        transform = config("dlinear")
        if arm=="local":
            transform["gamma_pd"]=0.
        res = fit_neural_route3("dlinear",part(tr,"train"),part(valid,"selection"),
              part(ev,"external"),{"model_baselines":{"dlinear":{"kernel":25,"adapter":True}}},
              route3_params=transform, seed=s, batch_size=256,epochs=100,patience=15,
              learning_rate=.001, weight_decay=.0001,lr_scheduler="cosine",device=f"cuda:{gpu}")
        path = DEST/f"net_{i}_{s}_{arm}.npz"
        np.savez_compressed(path,q=np.sort(res["eval_quantiles"],axis=-1),days=d[ev])
        dump(path.with_suffix(".json"),dict(zone=ZONES[i],seed=s,parameters=transform,
             gpu=gpu,counts=[int(a.sum()) for a in (tr,valid,ev)],sha256=ca.digest(path),
             training=res["metadata"]))
        print("network",path.name,flush=True)


def trees(i):
    import lightgbm as lgb
    from forecasting.drift_adaptation import compute_dual_window_weights
    d,x,y,p,_,ev = data(i)
    cfg = json.loads(R1.read_text())["R1_Winner"]["params"]
    if cfg["refit_days"]!=42 or cfg["window_long_days"]!=730:
        raise ValueError(cfg)
    args = {k:cfg[k] for k in ("tau_slow_days","tau_fast_days","min_weight","alpha_fast")}
    prediction = np.full((*y.shape,5),np.nan)
    checks = []
    for t in range(int(d[ev].min()),int(d.max()+1),42):
        tr = (d>=t-730)&(d<=t-2)
        now = (d>=t)&(d<t+42)
        if d[tr].max()+2>d[now].min():
            raise ValueError("Maturity failure")
        weights = compute_dual_window_weights(d[tr]*DAY,t*DAY,**args)
        for h in range(24):
            features = np.column_stack([x[:,h::24], x[:,-24:], p[:,h], p.mean(1),p.min(1),p.max(1)])
            for j, tau in enumerate(ca.TAU):
                reg = lgb.LGBMRegressor(objective="quantile",alpha=float(tau),n_estimators=60,
                      num_leaves=15,learning_rate=.05,n_jobs=1,random_state=2026,
                      verbosity=-1,force_col_wise=True,deterministic=True)
                reg.fit(features[tr], y[tr,h],sample_weight=weights)
                prediction[now,h,j] = reg.predict(features[now])
        checks.append([t,int(d[tr].min()),int(d[tr].max()),int(d[now].max()),int(tr.sum())])
        print("refit",i,t,flush=True)
    if not np.isfinite(prediction[ev]).all():
        raise ValueError("Missing model output")
    file = DEST/f"tree_{i}.npz"
    np.savez_compressed(file,q=np.sort(prediction[ev],axis=2),days=d[ev])
    dump(file.with_suffix(".json"),dict(zone=ZONES[i],refits=checks,sha256=ca.digest(file),
                                        lightgbm=lgb.__version__))


def score():
    out = {}
    direct = []
    for i,z in enumerate(ZONES):
        d,x,y,p,_,ev = data(i)
        d,y,p = d[ev],y[ev],p[ev]
        calendar = d-(TEST-START).days
        mask = calendar>=0
        direct.append(dict(zone=z,days=int(mask.sum()),day_ahead_mae=abs(y[mask]-p[mask]).mean()))
        def read(key):
            file = DEST/(key+".npz")
            if ca.digest(file)!=json.loads(file.with_suffix(".json").read_text())["sha256"]:
                raise ValueError(key)
            with np.load(file) as a:
                np.testing.assert_array_equal(a["days"],d)
                return a["q"].astype(float)
        def add(key, raw):
            q = feedback.replay(raw,y,d*DAY,delay=48)
            fake = y.copy()
            cut = len(y)//2
            fake[cut:] += 1e4
            test = feedback.replay(raw,fake,d*DAY,delay=48)
            np.testing.assert_array_equal(q[d<d[cut]+2],test[d<d[cut]+2])
            scores = stats.metrics(q[mask],y[mask])
            daily = np.zeros((366,1+len(stats.KEYS)))
            daily[calendar[mask]] = stats.masked(scores,np.ones(scores.shape[:2],bool),1)
            out.setdefault(key,[]).append(daily)
        t = read(f"tree_{i}")
        for s in ca.SEEDS:
            add("tree",t)
            for arm in ("local","anchor"):
                n = read(f"net_{i}_{s}_{arm}")
                add("network_"+arm,n)
                add("blend_"+arm,.5*(n+t))
    rows = []
    out = {k:np.stack(v).reshape(3,3,366,-1).mean(1) for k,v in out.items()}
    for k,v in out.items():
        stats.report(rows,v,stats.KEYS,dict(model=k,vs="level"),ZONES,False)
        refs = [] if k=="tree" else ["tree"]
        if k.endswith("_anchor"):
            refs.append(k.replace("anchor","local"))
        if k.startswith("blend"):
            refs.append(k.replace("blend","network"))
        for ref in refs:
            stats.report(rows,stats.difference(v,out[ref]),stats.KEYS,dict(model=k,vs=ref),ZONES)
    ca.write_csv(DEST/"direct.csv",direct)
    ca.write_csv(DEST/"results.csv",rows)


def main():
    DEST.mkdir(exist_ok=True)
    info = provenance(__file__,feedback.__file__,stats.__file__,R1,INPUT/"manifest.json")
    info["dst"] = prices()
    info["aligned"] = ca.digest(DEST/"inputs.npz")
    dump(DEST/"source.json",info)
    jobs = [(i,s,arm) for i in range(3) for s in ca.SEEDS for arm in ("local","anchor")]
    with ProcessPoolExecutor(7,mp_context=mp.get_context("spawn")) as pool:
        tasks = [pool.submit(trees,i) for i in range(3)]
        tasks += [pool.submit(net,(g,jobs[g::4])) for g in range(4)]
        for task in tasks:
            task.result()
    score()
    print("complete",flush=True)


if __name__=="__main__":
    main()
