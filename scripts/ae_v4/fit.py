"""Retrospective matched controls. Does not import the one-shot test runner."""
import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "1"

import json
import time
import concurrent.futures as cf
import multiprocessing as mp
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scripts.ae_revision import calibration as ca
from scripts.ae_revision import neural as nn
from forecasting.fair_eval_test import load_test_eval_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT.parent / "out"
OLD = Path(os.environ["AE_INPUT"])
DATA = OLD / "verified"
ARCH = DATA / "archive"
SEED = 2026
BASE = "33fcfa4f350695361ddc7e9ac72d202afba2dd98"
BRANCH = "research/ae-v4-validation-20261222"
NETWORKS = ("full", "patchtst", "dlinear")
ARMS = ("plain", "anchor", "compress", "global")
REGIONS = ca.REGIONS


def provenance():
    hashes = nn.source_hashes()
    for p in [Path(__file__).resolve(), Path(ca.__file__), ROOT / "scripts/ae_revision/server_queue.py"]:
        hashes[str(p.relative_to(ROOT))] = ca.digest(p)
    return dict(base=BASE, branch=BRANCH, code=hashes, fingerprint=nn.fingerprint(hashes),
                route3=ca.digest(ARCH/"frozen_configs/route3_selection_frozen_20261205.json"))


def prepare(reg):
    cfg = load_test_eval_config(nn.CONFIG)
    cfg["project_root"] = str(DATA)
    sp = nn.build_aligned_splits(cfg, reg, split_names=["train","selection","calibration","test"])
    parts = [replace(nn._attach_predispatch_meta(sp[k]), dataset=None)
             for k in ("train", "selection", "test")]
    with np.load(ARCH/"predictions_2023_2024"/f"{reg}_test_predictions.npz") as z:
        orig, y = ca.read_timeline(z)
    np.testing.assert_array_equal(parts[-1].origin_unix, orig)
    np.testing.assert_allclose(parts[-1].actual, y, atol=1e-5, rtol=0)
    arrays, meta = {}, {}
    for role, s in zip(nn.ROLES, parts):
        nn.require("predispatch_rrp_index" in s.metadata, "No predispatch metadata")
        arrays.update({role+x: s.inputs[x] for x in nn.INPUT_KEYS})
        for k in ("target", "actual", "origin_unix", "target_time_unix"):
            arrays[role+k] = getattr(s,k)
        arrays[role+"meta"] = np.array(json.dumps(s.metadata))
        meta[role] = dict(n=len(s), first=int(s.origin_unix[0]), last=int(s.target_time_unix.max()),
                          sample_hash=s.metadata["sample_hash"], input_hash=s.metadata["input_hash"])
    for a,b in zip(parts, parts[1:]):
        nn.require(a.target_time_unix.max() < b.origin_unix[0], "Temporal overlap")
    np.savez(OUT / f"{reg}.npz", **arrays)
    nn.write_json(OUT / f"{reg}.json", meta)
    print("aligned",reg,meta,flush=True)


def inputs(reg):
    with np.load(OUT/f"{reg}.npz", allow_pickle=False) as z:
        return [nn.AlignedSplit(inputs={x:z[k+x] for x in nn.INPUT_KEYS},
                                metadata=json.loads(z[k+"meta"].item()),
                                **{x:z[k+x] for x in ("target","actual","origin_unix","target_time_unix")})
                for k in nn.ROLES]


def design(model, arm):
    if arm == "global":
        return None
    conf = ARCH/"frozen_configs/route3_selection_frozen_20261205.json"
    p = json.loads(conf.read_text())[model]["R3_Winner"]["params"]
    if arm != "anchor":
        p["gamma_pd"] = 0.
    if arm != "compress":
        p.update(tau_price=1e30, tau_exog=None)
    return p


def work(device, tasks):
    nn.torch.set_num_threads(3)
    tag = provenance()["fingerprint"]
    for reg, model, arm in tasks:
        start = time.time()
        path = OUT/"fits"/f"{reg}_{model}_{arm}.npz"
        params, sha = nn.frozen_params(SimpleNamespace(repo=ROOT,archive=ARCH), reg, model)
        transform = design(model,arm)
        spec = dict(region=reg, model=model, arm=arm, seed=SEED, architecture=params,
                    source=tag, config=sha, transform=transform)
        if path.with_suffix(".json").is_file():
            old = json.loads(path.with_suffix(".json").read_text())
            nn.require(old["spec"] == spec and old["sha256"] == ca.digest(path), "Cache mismatch")
            continue
        print("start",time.ctime(),device,reg,model,arm,flush=True)
        tr,es,ev = inputs(reg)
        config = load_test_eval_config(nn.CONFIG)
        if model == "lightgbm":
            _,q,info = nn._run_single_trial(model,params,tr,es,ev,config,seed=SEED,
                                              device="cpu",tree_overrides={"n_jobs":12})
        else:
            cfg,lr,wd,sched = nn._build_model_config(config,model,params)
            result = nn.norm.fit_neural_route3(model,tr,es,ev,cfg,route3_params=transform,
                        seed=SEED,batch_size=256,epochs=100,patience=15,learning_rate=lr,
                        weight_decay=wd,lr_scheduler=sched,device=device,allow_test=True)
            q,info = result["eval_quantiles"],result["metadata"]
        q = np.sort(q,axis=-1)
        score = nn.metrics(q,ev.actual)
        np.savez_compressed(path,quantiles=q,origin_unix=ev.origin_unix,actual=ev.actual)
        nn.write_json(path.with_suffix(".json"),dict(spec=spec,sha256=ca.digest(path),metrics=score,
                      metadata=info,device=device,seconds=time.time()-start))
        print("finish",time.ctime(),path,score,flush=True)
        del tr,es,ev


def main():
    (OUT/"fits").mkdir(parents=True,exist_ok=True)
    info=provenance()
    nn.write_json(OUT/"fit_source.json",info)
    from scripts.ae_revision import server_queue as sq
    sq.REPO, sq.DATA, sq.ARCH, sq.FROZEN = OLD/"repo", DATA, OLD/"archive", ARCH
    for kind in ("data","archive"):
        sq.validate(kind)
    ca.inputs(ARCH)
    with cf.ProcessPoolExecutor(5,mp_context=mp.get_context("spawn")) as pool:
        list(pool.map(prepare,REGIONS))
        jobs = [(r,m,a) for m in NETWORKS for a in ARMS if not (m=="full" and a=="global")
                for r in REGIONS]
        # Balance the nine expensive DualTimesField fits across four devices.
        slots = [[] for _ in range(4)]
        cost = [0]*4
        for job in jobs:
            i = int(np.argmin(cost))
            slots[i].append(job)
            cost[i] += {"full":6,"patchtst":2,"dlinear":1}[job[1]]
        fs = [pool.submit(work,f"cuda:{i}",slot) for i,slot in enumerate(slots)]
        fs.append(pool.submit(work,"cpu",[(r,"lightgbm","global") for r in REGIONS]))
        for f in cf.as_completed(fs):
            f.result()
    nn.require(len(list((OUT/"fits").glob("*.json"))) == 36,"incomplete fits")
    print("36/36 completed",flush=True)


if __name__ == "__main__":
    main()
