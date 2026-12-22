"""Retrieve public NYISO DA and hourly integrated RT archives. No credentials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
import subprocess
import time
from zipfile import ZipFile


def validate(path, kind, year, month):
    with ZipFile(path) as z:
        if z.testzip() is not None:
            raise ValueError("Invalid ZIP checksum")
        first = date(year, month, 1)
        end = date(year + (month == 12), month % 12 + 1, 1)
        days = {f"{year}{month:02}{d:02}{kind}_zone.csv" for d in range(1, (end-first).days+1)}
        if set(z.namelist()) != days:
            raise ValueError(f"Check days for {path.name}: {sorted(days ^ set(z.namelist()))[:3]}")


def get(job):
    root, kind, year, month = job
    name = f"{year}{month:02}01{kind}_zone_csv.zip"
    url = "https://mis.nyiso.com/public/csv/" + kind + "/" + name
    target = root / name
    for attempt in range(4):
        try:
            if not target.exists():
                tmp = target.with_suffix(".part")
                subprocess.run(["curl", "-fsSL", "--max-time", "65", "-o", str(tmp), url], check=True)
                validate(tmp, kind, year, month)
                tmp.replace(target)
            validate(target, kind, year, month)
            print(name, target.stat().st_size, flush=True)
            return name, dict(url=url, sha256=hashlib.sha256(target.read_bytes()).hexdigest())
        except Exception as e:
            print(str(e), flush=True)
            if attempt == 3:
                return name, None
            time.sleep(2**attempt)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    root = p.parse_args().out
    root.mkdir(exist_ok=True, parents=True)
    jobs = [(root,k,y,m) for y in range(2019,2025) for m in range(1,13)
            for k in ("damlbmp","rtlbmp")]
    with ThreadPoolExecutor(5) as pool:
        files = dict(pool.map(get, jobs))
    if not all(files.values()):
        raise ValueError([k for k,v in files.items() if not v])
    (root/"manifest.json").write_text(json.dumps(files,indent=2)+"\n")
