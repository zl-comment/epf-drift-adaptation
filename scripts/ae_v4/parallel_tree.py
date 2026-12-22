"""Precompute the pending TAS1 fixed-tree job using independent lead fits.

Use the original inputs, estimator, selection loop, seed, per-booster thread count
and iteration limits. The ordinary queue consumes only a completed, validated
cache. A concurrent owner of the task always keeps its own output.
"""
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
import json
import os
import time
import numpy as np
from pathlib import Path

from . import fit
from forecasting import aligned_baselines
from forecasting.lightgbm.model import fit_horizon


def independent(kind,x_train,y_train,x_select,y_select,x_eval,**kwargs):
    if kind!="lightgbm" or y_train.shape[1]!=24:
        raise ValueError("Only for the 24 native LightGBM fits")
    def one(h):
        result=fit_horizon(h,x_train,y_train,x_select,y_select,x_eval,**kwargs)
        print("horizon",h+1,result[1],time.ctime(),flush=True)
        return result
    with ThreadPoolExecutor(6) as pool:
        out=list(pool.map(one,range(24)))
    predictions,chosen,fitted,traces=map(list,zip(*out))
    return np.stack(predictions,axis=1),chosen,fitted,traces


def main():
    out=fit.OUT
    tmp=out/"parallel"
    reg="TAS1"
    previous=out/"fits/QLD1_lightgbm_global.json"
    if previous.exists():
        print("Serial fit already scheduled, no extra work.")
        return
    (tmp/"fits").mkdir(parents=True,exist_ok=True)
    (tmp/f"{reg}.npz").symlink_to(out/f"{reg}.npz")
    with patch.object(fit,"OUT",tmp),patch.object(aligned_baselines,"_fit_native_trees",independent):
        fit.work("cpu",[(reg,"lightgbm","global")])
    p=tmp/"fits/TAS1_lightgbm_global.json"
    entry=json.loads(p.read_text())
    entry["parallel_runner"]={"sha256":fit.ca.digest(Path(__file__)),"workers":6,
                              "order":"fixed horizon index, independent fits"}
    fit.nn.write_json(p,entry)
    if previous.exists():
        print("Concurrent queue owns task. Results kept separate.",flush=True)
        return
    # Exclusive hard links, JSON last, make the normal cache validation mandatory.
    for f in (p.with_suffix(".npz"),p):
        os.link(f,out/"fits"/f.name)
    print("Published pending control",flush=True)


if __name__=="__main__":
    main()
