"""Fetch official monthly files, including December for alignment checks."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen, Request
import json
import shutil
import time
import zipfile

from forecasting import build_pdpasa_exogenous as pa, build_predispatch_exogenous as pd
from scripts.ae_revision import calibration as ca

WORK = Path(__file__).resolve().parents[3]/"period"
CACHE = WORK/"mmsdm"
ALL=(*pd.TABLES,pd.INTERCONNECTOR_TABLE)
OTHERS=("TRADINGPRICE","DISPATCHREGIONSUM","PDPASA_REGIONSOLUTION","STPASA_REGIONSOLUTION")
MONTHS=pd._months("2024-12","2025-03")


def fetch(job):
    yr,mo,key=job
    path=pd._cache_path(CACHE,key,yr,mo)
    for i in range(3):
        try:
            # Substring matching DISPATCHREGIONSUM also returns PREDISPATCHREGIONSUM.
            lookup = "%23"+key+"%23" if key=="DISPATCHREGIONSUM" else key
            url=pd._archive_url(yr,mo,key,None) if key in ALL else pa._discover_archive(yr,mo,lookup)
            if not path.exists():
                tmp=path.with_suffix(".part")
                with urlopen(Request(url,headers={"User-Agent":"epf-research/1.0"}),timeout=150) as r,tmp.open("wb") as f:
                    shutil.copyfileobj(r,f)
                if not zipfile.is_zipfile(tmp):
                    raise ValueError(f"Incomplete response {tmp.stat().st_size}")
                tmp.replace(path)
            with zipfile.ZipFile(path) as z:
                if z.testzip() is not None:
                    raise ValueError("CRC error")
            print("validated",path.name,path.stat().st_size,flush=True)
            return dict(file=path.name,url=url,sha256=ca.digest(path))
        except Exception as e:
            print("attempt",i+1,path.name,str(e)[:180],flush=True)
            time.sleep(3*(i+1))
    return dict(file=path.name,failed=True)


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(4) as pool:
        records=list(pool.map(fetch,[(y,m,t) for y,m in MONTHS for t in (*ALL,*OTHERS)]))
    ca.write_json(WORK/"sources.json",dict(files=records,downloader=ca.digest(Path(__file__))))
    if any("failed" in x for x in records):
        raise RuntimeError("Incomplete download")
    print("download complete",len(records),flush=True)
