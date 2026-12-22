"""Two additional network-only interventions. Preserve V4 input order and optimizer."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from types import SimpleNamespace
import json
import time
from unittest.mock import patch

import numpy as np
from scripts.ae_v4 import fit as old
from scripts.ae_v5.common import (
    V4, ARCH, ROOT, OUT, MODELS, SEED, ca, config, dump, provenance,
)

nn = old.nn
old.OUT = V4  # old.inputs is read only
FITS = OUT / "fits"


class WithoutPrice(nn.norm.RobustAnchorTransform):
    """Neutralize the current predispatch price channel *after* local normalization."""
    def transform_split(self, split, **kw):
        if self.gamma_pd != 0:
            raise ValueError("Cannot mask a price still used as an anchor")
        out, stats = super().transform_split(split, **kw)
        idx = int(split.metadata["predispatch_rrp_index"])
        out.inputs["future_exogenous"][..., idx] = 0
        np.testing.assert_array_equal(stats.anchor, np.broadcast_to(stats.median, stats.anchor.shape))
        return out, stats


def work(gpu, jobs, tag):
    nn.torch.set_num_threads(2)
    nn.torch.cuda.set_device(gpu)
    device = f"cuda:{gpu}"
    for r, m, arm in jobs:
        start = time.time()
        path = FITS / f"{r}_{m}_{arm}.npz"
        params, sha = nn.frozen_params(SimpleNamespace(repo=ROOT, archive=ARCH), r, m)
        p = config(m)
        cls = nn.norm.RobustAnchorTransform
        if arm == "noprice":
            cls = WithoutPrice
            p["gamma_pd"] = 0.
        elif arm == "uncapped":
            p["c_pd"] = 1e12
        else:
            raise ValueError(arm)
        spec = dict(region=r, model=m, arm=arm, seed=SEED, architecture=params, source=tag,
                    config=sha, transform=p, input_hash=ca.digest(V4/f"{r}.npz"))
        meta = path.with_suffix(".json")
        if meta.exists():
            saved = json.loads(meta.read_text())
            if saved["spec"] != spec or ca.digest(path) != saved["sha256"]:
                raise ValueError(f"Cache mismatch {path}")
            continue
        print("start", time.ctime(), device, r, m, arm, flush=True)
        tr, es, ev = old.inputs(r)
        for role, sp in zip(nn.ROLES, (tr, es, ev)):
            checked = json.loads((V4/f"{r}.json").read_text())[role]
            if sp.metadata["input_hash"] != checked["input_hash"] or len(sp) != checked["n"]:
                raise ValueError("Input changed")
        if arm == "uncapped":
            for sp in (tr, es, ev):
                _, price = nn.norm.extract_raw_predispatch_rrp(sp)
                if not np.isfinite(price).all() or np.abs(price).max() > 1e9 or p["sigma_floor"] < 1:
                    raise ValueError("Verify that the numerical bound never binds")
        cfg, lr, wd, sched = nn._build_model_config(old.load_test_eval_config(nn.CONFIG), m, params)
        with patch.object(nn.norm, "RobustAnchorTransform", cls):
            res = nn.norm.fit_neural_route3(
                m, tr, es, ev, cfg, route3_params=p, seed=SEED, batch_size=256,
                epochs=100, patience=15, learning_rate=lr, weight_decay=wd,
                lr_scheduler=sched, device=device, allow_test=True)
        q = np.sort(res["eval_quantiles"], axis=-1)
        if not np.isfinite(q).all() or q.shape != (ca.N, 24, 5):
            raise ValueError("Forecast integrity")
        np.savez_compressed(path, quantiles=q, origin_unix=ev.origin_unix, actual=ev.actual)
        dump(meta, dict(spec=spec, sha256=ca.digest(path), metrics=nn.metrics(q,ev.actual),
                        metadata=res["metadata"], device=device, seconds=time.time()-start))
        print("finish", time.ctime(), device, path.name, flush=True)
        del tr, es, ev, res, q


if __name__ == "__main__":
    FITS.mkdir(parents=True, exist_ok=True)
    ca.inputs(ARCH)
    info = provenance(__file__)
    info["torch"] = nn.torch.__version__
    info["gpu"] = [nn.torch.cuda.get_device_name(i) for i in range(4)]
    dump(OUT/"fit_source.json", info)
    slots = [[] for _ in range(4)]
    cost = np.zeros(4)
    for m in MODELS:
        for arm in ("uncapped", "noprice"):
            for r in ca.REGIONS:
                i = int(cost.argmin())
                slots[i].append((r, m, arm))
                cost[i] += {"full":5, "patchtst":2, "dlinear":1}[m]
    with ProcessPoolExecutor(4, mp_context=mp.get_context("spawn")) as pool:
        tasks = [pool.submit(work, i, job, info["fingerprint"]) for i, job in enumerate(slots)]
        for task in tasks:
            task.result()
    if len(list(FITS.glob("*.json"))) != 18:
        raise ValueError("Incomplete fit")
    print("18/18", flush=True)
