"""Extend read-only 2015-2024 data in a new directory. Reject gaps and revised overlap."""
from datetime import datetime
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from .period_data import pa, pd as pre, MONTHS, ALL, OTHERS, CACHE, WORK
from .panels import ca, DATA, record

EX = WORK/"data/aemo_exogenous"
NEM = WORK/"data/aemo_nem"
FROM = int(datetime(2025,1,1,tzinfo=ca.AEST).timestamp())
END = int(datetime(2025,4,1,tzinfo=ca.AEST).timestamp())
FIRST = int(datetime(2024,12,1,tzinfo=ca.AEST).timestamp())
RAW = WORK/"forecasts"


def realised():
    keys=["SETTLEMENTDATE","REGIONID"]
    observations=[]
    for yr,mo in MONTHS:
        def table(key,cols):
            return pre._read_table(pre._cache_path(CACHE,key,yr,mo),key,keys+cols)
        price=table("TRADINGPRICE",["RRP"])
        demand=table("DISPATCHREGIONSUM",["INTERVENTION","TOTALDEMAND"])
        demand=demand[demand.INTERVENTION==0]
        frame=price.merge(demand,on=keys,validate="one_to_one")
        frame["hour"]=(pre._parse_aest(frame.SETTLEMENTDATE)-300)//3600*3600
        observations.append(frame)
    df=pd.concat(observations)
    for r in ca.REGIONS:
        h=df[df.REGIONID==r].groupby("hour")
        ix=np.arange(FIRST,END,3600)
        np.testing.assert_array_equal(h.size().loc[ix].to_numpy(),12)
        original=DATA/"aemo_nem"/f"{r.lower()}_hourly.csv"
        old=pd.read_csv(original)
        ts=pd.to_datetime(old.delivery_start_aest)
        np.testing.assert_array_equal(ts.iloc[-744:].map(lambda t:int(t.timestamp())),ix[:744])
        values=h[["RRP","TOTALDEMAND"]].mean().loc[ix].to_numpy()
        for i,k in enumerate(["rrp_aud_per_mwh","total_demand_mw"]):
            diff=values[:744,i]-old[k].to_numpy()[-744:]
            print("overlap",r,k,"n",len(diff),"max",abs(diff).max(),"mae",abs(diff).mean(),flush=True)
            np.testing.assert_allclose(diff,0,atol=1e-6,rtol=0)
        if not np.isfinite(values).all():
            raise ValueError("Invalid prices/loads")
        dest=NEM/original.name
        shutil.copyfile(original,dest)
        with dest.open("a") as out:
            for t,(p,d) in zip(ix[744:],values[744:]):
                a,b=(datetime.fromtimestamp(x,ca.AEST).isoformat() for x in (t,t+3600))
                out.write(f"{a},{b},{r},{p:.10f},{d:.10f},5,12,test\n")


def reserves():
    start,end=[datetime.fromtimestamp(i,ca.AEST) for i in (FIRST,END+3600)]
    runs,st=({r:{} for r in ca.REGIONS} for _ in range(2))
    for yr,mo in MONTHS:
        for key,func,d in (("PDPASA_REGIONSOLUTION",pa._read_month,runs),
                           ("STPASA_REGIONSOLUTION",pa._read_stpasa_month,st)):
            print(yr,mo,key,func(pre._cache_path(CACHE,key,yr,mo),d,start,end),flush=True)
    for r in ca.REGIONS:
        print(pa._write_region(r,runs[r],st[r],RAW/f"{r.lower()}_pdpasa.npz"),flush=True)


def combine():
    checks={}
    for r in ca.REGIONS:
        for kind in ("predispatch","predispatch_interconnector","pdpasa"):
            filename=f"{r.lower()}_{kind}.npz"
            with np.load(DATA/"aemo_exogenous"/filename) as a, np.load(RAW/filename) as b:
                x,y=a["forecast_origin_unix"],b["forecast_origin_unix"]
                old=x<FROM
                new=(y>=FROM)&(y<END)
                required=np.arange(FROM,END-23*3600,3600)
                np.testing.assert_array_equal(y[new][:len(required)],required)
                comp=np.arange(FROM-28*86400,FROM,3600)
                ia,ib=np.searchsorted(x,comp),np.searchsorted(y,comp)
                np.testing.assert_array_equal(x[ia],comp)
                np.testing.assert_array_equal(y[ib],comp)
                joined={}
                for key in a.files:
                    np.testing.assert_allclose(a[key][ia],b[key][ib],rtol=0,atol=1e-5)
                    joined[key]=np.concatenate([a[key][old],b[key][new]])
                origins=joined["forecast_origin_unix"]
                if (joined["source_last_changed_unix"]>origins).any():
                    raise ValueError("Late input")
                checks[filename]=dict(n_overlap=len(comp),n_new=int(new.sum()),keys=a.files)
                print(filename,checks[filename],flush=True)
                np.savez_compressed(EX/filename,**joined)
    ca.write_json(WORK/"overlap.json",checks)


def main():
    record(WORK/"check")
    paths=[pre._cache_path(CACHE,k,y,m) for y,m in MONTHS for k in (*ALL,*OTHERS)]
    ca.write_json(WORK/"raw_sha.json",{p.name:ca.digest(p) for p in paths})
    for folder in (EX,NEM,RAW,EX/"raw_gas"):
        folder.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(DATA/"aemo_exogenous/raw_gas/dwgm_prices.csv",EX/"raw_gas/dwgm_prices.csv")
    realised()
    for kind,func in (("predispatch",pre.build),("predispatch_interconnector",pre.build_interconnector)):
        if not all((RAW/f"{r.lower()}_{kind}.npz").is_file() for r in ca.REGIONS):
            func("2024-12","2025-03",CACHE,RAW)
    if not all((RAW/f"{r.lower()}_pdpasa.npz").is_file() for r in ca.REGIONS):
        reserves()
    combine()
    ca.write_json(WORK/"dataset.json",{str(p.relative_to(WORK)):ca.digest(p)
                                      for p in (WORK/"data").rglob("*") if p.is_file()})
    print("All overlaps and new origins verified",flush=True)


if __name__=="__main__":
    main()
