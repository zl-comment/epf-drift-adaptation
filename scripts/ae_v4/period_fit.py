"""Fixed-protocol Q1 evaluation. Preserve the prior 42-day schedule and selection."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import json
from types import SimpleNamespace
from dataclasses import replace

import numpy as np
from .fit import nn, ca, OLD, ARCH, OUT, SEED, provenance, load_test_eval_config, inputs
from .extend import WORK, FROM, END
from .panels import MODELS, record
from scripts.ae_revision import tree
from forecasting.drift_adaptation import TimelineMemmapCache
from forecasting.drift_adaptation._lgbm_worker import fit_predict_full_block_multi_slice_task

DIR=WORK/"forecast"
CONFIG=ARCH/"frozen_configs"
DAY=86400


def prepare(reg):
    cfg=load_test_eval_config(nn.CONFIG)
    cfg["project_root"]=str(WORK)
    cfg["data"]["split_boundaries"]["test"]["end_exclusive"]="2025-04-01"
    cfg["data"]["load_end_exclusive"]="2025-04-01"
    parts=nn.build_aligned_splits(cfg,reg,split_names=["train","selection","calibration","test"])
    tr,es,prev=inputs(reg)
    for old,new in zip((tr,es,prev),[parts[k] for k in ("train","selection","test")]):
        np.testing.assert_array_equal(old.origin_unix,new.origin_unix[:len(old)])
        np.testing.assert_array_equal(old.actual,new.actual[:len(old)])
        for k in nn.INPUT_KEYS:
            np.testing.assert_allclose(old.inputs[k],new.inputs[k][:len(old)],rtol=1e-6,atol=1e-5,
                                       err_msg=f"{reg}: input changed {k}")
    del tr,es,prev
    tst=parts["test"]
    i=int(np.searchsorted(tst.origin_unix,FROM))
    ev=nn._slice_split(tst,i,len(tst),label="test")
    np.testing.assert_array_equal(ev.origin_unix,np.arange(FROM,END-23*3600,3600))
    print("unchanged history, aligned",reg,len(ev),flush=True)
    cache=WORK/"timeline"/reg
    if (cache/"meta.json").exists():
        tl=TimelineMemmapCache.load(cache)
    else:
        tl=TimelineMemmapCache.from_splits(list(parts.values()),cache,region=reg,
                    timeline_id="extended",fold_bounds={"q1":(FROM,END-23*3600)},
                    warmup_bounds={},allow_test=True)
    np.savez(DIR/f"{reg}_ev.npz",**ev.inputs,actual=ev.actual,origin=ev.origin_unix,
             targets=ev.target_time_unix,target=ev.target,metadata=json.dumps(ev.metadata))
    origin=tl.load_origin_unix()
    times=tl.load_target_time_unix()
    params=json.loads((CONFIG/"route1_selection_frozen_20261204.json").read_text())["R1_Winner"]["params"]
    kernel={k:params[k] for k in ("window_long_days","tau_slow_days","tau_fast_days","alpha_fast","min_weight")}
    src=OLD/"out"/("trees" if reg=="NSW1" else "trees_other")/(reg+".json")
    initial=json.loads(src.read_text())
    if initial["hpo_sha256"]!=ca.digest(CONFIG/"backbone_hpo"/reg/"lightgbm_frozen_best.json"):
        raise ValueError("Frozen architecture mismatch")
    jobs=[]
    begin=int(parts["calibration"].origin_unix[0])
    interval=42*DAY
    first=begin+(FROM-begin)//interval*interval
    for j,t in enumerate(range(first,END-23*3600,interval)):
        tridx,weights,_=tree.training_rows(origin,times,t,kernel)
        idx=np.flatnonzero((origin>=max(t,FROM))&(origin<t+interval))
        jobs.append(dict(job_id=f"{reg}_{j}",tr_idx=tridx,ev_idx=idx,w_tr=weights,
                      x_path=str(tl.x_path),y_path=str(tl.y_path),selected_rounds=initial["rounds"],
                      target_mean=tl.target_mean,target_std=tl.target_std,lgb_params=initial["hpo"],
                      seed=SEED,num_threads=8))
    np.testing.assert_array_equal(np.concatenate([origin[x["ev_idx"]] for x in jobs]),ev.origin_unix)
    ca.write_json(DIR/(reg+"_setup.json"),dict(rounds_hash=ca.digest(src),rounds=initial["rounds"],
             sample=ev.metadata["sample_hash"],input_hash=ev.metadata["input_hash"],start_refit=first,
             n=len(ev),refits=[dict(n=len(k["tr_idx"]),first=int(origin[k["ev_idx"][0]]),
                      latest_target=int(times[k["tr_idx"],-1].max())) for k in jobs]))
    return jobs


def save(name,q,meta):
    if q.shape!=(2137,24,5) and not name.rsplit("_",1)[-1].isnumeric():
        raise ValueError(q.shape)
    if not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any():
        raise ValueError(name)
    file=DIR/(name+".npz")
    np.savez_compressed(file,quantiles=q)
    nn.write_json(file.with_suffix(".json"),dict(sha256=ca.digest(file),metadata=meta))
    print("finished",name,q.shape,flush=True)


def roll(job):
    result=fit_predict_full_block_multi_slice_task(job)
    save(job["job_id"],result["quantiles"],dict(rows=len(job["tr_idx"]),rounds=job["selected_rounds"]))


def nets(reg,gpu):
    nn.torch.set_num_threads(3)
    tr,es,_=inputs(reg)
    with np.load(DIR/f"{reg}_ev.npz") as z:
        ev=nn.AlignedSplit(inputs={k:z[k] for k in nn.INPUT_KEYS},actual=z["actual"],
                           origin_unix=z["origin"],target_time_unix=z["targets"],
                           target=z["target"],metadata=json.loads(z["metadata"].item()))
    transforms=json.loads((CONFIG/"route3_selection_frozen_20261205.json").read_text())
    for name in MODELS:
        params,sha=nn.frozen_params(SimpleNamespace(repo=nn.ROOT,archive=ARCH),reg,name)
        cfg,lr,wd,sched=nn._build_model_config(load_test_eval_config(nn.CONFIG),name,params)
        result=nn.norm.fit_neural_route3(name,tr,es,ev,cfg,
                  route3_params=transforms[name]["R3_Winner"]["params"],seed=SEED,
                  epochs=100,patience=15,batch_size=256,learning_rate=lr,weight_decay=wd,
                  lr_scheduler=sched,device=f"cuda:{gpu}",allow_test=True)
        save(reg+"_"+name,np.sort(result["eval_quantiles"],axis=-1),
             dict(config=sha,details=result["metadata"]))


def main():
    for k,d in json.loads((WORK/"dataset.json").read_text()).items():
        if ca.digest(WORK/k)!=d:
            raise ValueError(k)
    record(DIR)
    info=provenance()
    info["tree_sha"]=ca.digest(Path(tree.__file__))
    info["dataset_sha"]=ca.digest(WORK/"dataset.json")
    ca.write_json(DIR/"training.json",info)
    with ProcessPoolExecutor(7,mp_context=mp.get_context("spawn")) as pool:
        jobs=list(pool.map(prepare,ca.REGIONS))
        fs=[pool.submit(nets,r,g) for r,g in zip(ca.REGIONS,[0,1,3])]
        fs.extend(pool.submit(roll,j) for block in zip(*jobs) for j in block)
        for f in as_completed(fs):
            f.result()
    print("Completed Q1 fits",flush=True)


if __name__=="__main__":
    main()
