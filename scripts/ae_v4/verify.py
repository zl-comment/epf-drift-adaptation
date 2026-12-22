"""Independent checks of the exported summaries and chronological validation bundle."""
import json
import csv
import sys
from pathlib import Path

import numpy as np

from .panels import ca, st, OUT, OLD, ARCH, ROOT, NAMES, GRIDS, DAYS, CASH, METRICS, DATA
from .fit import provenance, SEED

PERIOD = ROOT.parent/"period"


def read(file):
    return json.loads(file.read_text())


def check_sources(file):
    src=read(file)
    for k,sha in src.get("sources_sha256",src.get("code",{})).items():
        assert ca.digest(ROOT/k)==sha, k


def check_summaries(mode):
    dest=OUT/"results"/mode
    check_sources(dest/"source.json")
    check_sources(OUT/mode/"source.json")
    files=read(dest/"panels.json")
    assert len(files)==(3 if mode=="fitted" else 9)
    for k,d in files.items():
        assert ca.digest(OUT/mode/k)==d
    v=read(dest/"values.json")
    for name,a in v.items():
        if "annual" in a:
            np.testing.assert_allclose(a["annual"],a["sales"]-a["purchases"]-a["wear"],atol=1e-8)
            np.testing.assert_allclose(a["sales"],a["peak_sales"]+a["other_sales"],atol=1e-8)
            assert a["discharge"]>=a["peak_discharge"]>=0
        else:
            for k in (80,90):
                u,l=("high","low") if k==80 else ("h90","l90")
                np.testing.assert_allclose(a["c"+str(k)]+a[u]+a[l],100.,atol=1e-8)
                np.testing.assert_allclose(a["gap"+str(k)],abs(a[u]-a[l]),atol=1e-8)
    with (dest/"paired.csv").open() as f:
        rows=list(csv.DictReader(f))
    for row in rows:
        a,b,k=row["model"],row["reference"],row["metric"]
        if b=="interaction":
            aa=a.replace("_both_roll","_both_fixed")
            x=v[a][k]-v[aa][k]-v[a.replace("_both_","_global_")][k]+v[aa.replace("_both_","_global_")][k]
        else:
            x=v[a][k]-v[b][k]
        np.testing.assert_allclose(x,float(row["estimate"]),rtol=0,atol=1e-8)
        assert np.isfinite([float(row[t]) for t in ("low95","high95")]).all()
        assert float(row["low95"])<=float(row["high95"])
    if mode=="economics":
        for r in ca.REGIONS:
            with np.load(ARCH/"predictions_2023_2024"/f"{r}_test_predictions.npz") as z:
                o,y=ca.read_timeline(z)
            with np.load(DATA/"aemo_exogenous"/f"{r.lower()}_predispatch.npz") as em:
                idx=np.searchsorted(em["forecast_origin_unix"],o[DAYS])
                spot=em["predispatch_rrp"][idx].astype(float)
            _,ch,dis=st.plan(spot,spot)
            ref=st.settle(y[DAYS],ch,dis)
            with np.load(OUT/mode/f"{r}_2026.npz") as data:
                np.testing.assert_allclose(ref,data["base__aemo"][:,0]/.0365,atol=1e-6)
    if mode=="frozen":
        with (dest/"lead.csv").open() as f:
            lead=list(csv.DictReader(f))
        for n in ("tree",*NAMES):
            subset=[a for a in lead if a["model"]==n]
            assert len(subset)==24
            for m in METRICS:
                np.testing.assert_allclose(np.mean([float(a[m]) for a in subset]),v[n+"__all"][m],atol=1e-8)
        assert np.round([v[x+"__all"]["qs"] for x in ("tree",*NAMES)],2).tolist()==[23.01,23.11,23.19,23.22]
    if mode=="fitted":
        src=read(OUT/"fit_source.json")
        check_sources(OUT/"fit_source.json")
        paths=list((OUT/"fits").glob("*.json"))
        assert len(paths)==36
        for p in paths:
            meta=read(p)
            assert ca.digest(p.with_suffix(".npz"))==meta["sha256"]
            assert meta["spec"]["source"]==src["fingerprint"]
            assert meta["spec"]["seed"]==SEED
        for r in ca.REGIONS:
            with np.load(OUT/mode/f"{r}_2026.npz") as vfit,np.load(OUT/"frozen"/f"{r}_2026.npz") as vold:
                for n in NAMES:
                    for tag in ("all","actual"):
                        np.testing.assert_allclose(vfit[n+"_both_roll__"+tag],vold[n+"_50__"+tag],rtol=0,atol=1e-8)
    return dict(panels=len(files),estimates=len(v),paired_rows=len(rows))


def check_q1():
    check_sources(PERIOD/"forecast/source.json")
    check_sources(PERIOD/"forecast/training.json")
    for k,sha in read(PERIOD/"dataset.json").items():
        assert ca.digest(PERIOD/k)==sha
    src=read(PERIOD/"sources.json")["files"]
    assert len(src)==28 and {x["file"]:x["sha256"] for x in src}==read(PERIOD/"raw_sha.json")
    assert len(read(PERIOD/"overlap.json"))==9
    results=read(PERIOD/"result/regional.json")
    for r,d in results.items():
        setup=read(PERIOD/"forecast"/(r+"_setup.json"))
        for j,block in enumerate(setup["refits"]):
            t=setup["start_refit"]+42*j*86400
            assert block["latest_target"]<=t-86400<=block["first"]
        for n,a in d.items():
            with np.load(PERIOD/"forecast"/f"final_{r}_{n}.npz") as z:
                y,q=z["y"],z["q"]
                assert q.shape==(2137,24,5) and np.isfinite(q).all()
                assert (np.diff(q,axis=-1)>=0).all()
                np.testing.assert_allclose(ca.scores(q,y).mean(0)[:3],[a["qs"],a["mae"],a["coverage"]])
                _,ch,dis=st.forecast_plan(q[::24],.25)
                net=st.settle(y[::24],ch,dis)
                assert len(net)==90
                np.testing.assert_allclose(net,z["cash"][:,0]/.0365,atol=1e-6)
    return dict(regions=list(results),origins=2137,days=90,inputs=len(src))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use the default Python mode to enable all checks")
    for mode in sys.argv[1:]:
        result=check_q1() if mode=="q1" else check_summaries(mode)
        ca.write_json(OUT/"results"/("verified_"+mode+".json"),
                      dict(checks=result,verifier=ca.digest(Path(__file__))))
        print(mode,result,flush=True)
