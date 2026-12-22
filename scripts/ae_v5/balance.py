"""Compute late queue entries on already idle cards. Do not replace a primary worker's output."""
import json
import os
import sys
from scripts.ae_v5 import fit
from scripts.ae_v5.common import OUT, ca, provenance, dump

if __name__ == "__main__":
    gpu = int(sys.argv[1])
    extra = sys.argv[2:] == ["uncapped"]
    if gpu not in (0,1):
        raise ValueError(gpu)
    region = ("QLD1","TAS1")[gpu]
    log = OUT.parent/"logs/fit1"
    tag = json.loads((OUT/"fit_source.json").read_text())["fingerprint"]
    if tag!=provenance(fit.__file__)["fingerprint"]:
        raise ValueError("Mismatched training implementation")
    dest = fit.FITS
    fit.FITS = OUT/(f"balance_{gpu}" + ("_uncapped" if extra else ""))
    fit.FITS.mkdir(exist_ok=True)
    dump(fit.FITS/"source.json",provenance(__file__,fit.__file__))
    jobs = ([("TAS1","patchtst","uncapped")] if extra else
            [(region,model,"noprice") for model in ("dlinear","patchtst")])
    for job in jobs:
        name = "_".join(job)
        def started():
            return any(line.startswith("start") and line.endswith(" ".join(job))
                       for line in log.read_text().splitlines())
        if started():
            continue
        fit.work(gpu,[job],tag)
        q = fit.FITS/(name+".npz")
        meta = q.with_suffix(".json")
        if (json.loads(meta.read_text())["sha256"]!=ca.digest(q) or started()):
            print("Primary retained",name)
            continue
        # Link only complete files. os.link fails if there is an existing target.
        os.link(q,dest/q.name)
        os.link(meta,dest/meta.name)
        print("Published",name,flush=True)
