"""Export and verify Hugging Face Dataset & Model packages for epf-drift-adaptation.

Builds two clean, self-contained directories under outputs/hf_packages/:
  1. aemo-epf-2015-2024/       (~248 MB processed AEMO NEM price/demand + point-in-time exogenous data)
  2. epf-drift-adaptation-v1/  (36 verified neural .pt checkpoints + fitted RobustAnchorTransform states
                                + Route 1 LightGBM final quantile boosters + frozen JSONs + 2023-2024
                                formal test prediction .npz artifacts & summary metrics)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import queue
import shutil
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np

from forecasting.aligned_scoring import QUANTILE_LEVELS
from forecasting.drift_adaptation import TimelineMemmapCache, compute_dual_window_weights, fit_neural_route3
from forecasting.fair_eval_test import load_test_eval_config
from scripts.run_drift_adaptation_test_eval import (
    CONFIG_PATH,
    DEFAULT_OUT_DIR,
    FAIR_DEV_ROOT,
    FROZEN_PATHS,
    REGIONS,
    SEEDS,
    _build_model_config,
    _load_backbone_params,
    _load_split_cache,
    verify_and_load_frozen_selections,
)

HF_PKG_ROOT = Path("outputs/hf_packages")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy_if_needed(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_file() and dst.stat().st_size == src.stat().st_size:
        return
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def build_dataset_package(pkg_dir: Path) -> dict[str, Any]:
    """Assemble clean processed AEMO 2015-2024 dataset package (~248 MB)."""
    pkg_dir.mkdir(parents=True, exist_ok=True)

    # Also ensure local repo data/aemo_nem/ has the 3 hourly CSVs for self-contained paths
    local_nem_dir = Path("data/aemo_nem")
    local_nem_dir.mkdir(parents=True, exist_ok=True)
    src_nem_dir = Path("../electricity-price-forecasting-research/data/multi_market_energy_reserve/aemo_nem")

    file_pairs: list[tuple[Path, str]] = []
    for r_low in ("nsw1", "qld1", "tas1"):
        csv_src = local_nem_dir / f"{r_low}_hourly.csv"
        if not csv_src.is_file():
            ext_src = src_nem_dir / f"{r_low}_hourly.csv"
            if not ext_src.is_file():
                raise FileNotFoundError(f"Missing {ext_src}")
            _copy_if_needed(ext_src, csv_src)
        file_pairs.append((csv_src, f"aemo_nem/{r_low}_hourly.csv"))
        file_pairs.append((Path(f"data/aemo_exogenous/{r_low}_pdpasa.npz"), f"aemo_exogenous/{r_low}_pdpasa.npz"))
        file_pairs.append((Path(f"data/aemo_exogenous/{r_low}_predispatch.npz"), f"aemo_exogenous/{r_low}_predispatch.npz"))
        file_pairs.append(
            (
                Path(f"data/aemo_exogenous/{r_low}_predispatch_interconnector.npz"),
                f"aemo_exogenous/{r_low}_predispatch_interconnector.npz",
            )
        )

    file_pairs.extend(
        [
            (Path("data/aemo_exogenous/predispatch_summary.json"), "aemo_exogenous/predispatch_summary.json"),
            (
                Path("data/aemo_exogenous/predispatch_interconnector_summary.json"),
                "aemo_exogenous/predispatch_interconnector_summary.json",
            ),
            (Path("data/aemo_exogenous/raw_gas/dwgm_prices.csv"), "aemo_exogenous/raw_gas/dwgm_prices.csv"),
        ]
    )

    manifest_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for src, rel_dst in file_pairs:
        if not src.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {src}")
        dst = pkg_dir / rel_dst
        _copy_if_needed(src, dst)
        sz = int(dst.stat().st_size)
        total_bytes += sz
        manifest_files[rel_dst] = {"size_bytes": sz, "sha256": _sha256_file(dst)}

    manifest = {
        "dataset_id": "aemo-epf-2015-2024",
        "regions": list(REGIONS),
        "time_span": "2015-01-01 to 2025-01-01 (Australia/Brisbane AEST, UTC+10)",
        "total_bytes": total_bytes,
        "files": manifest_files,
    }
    (pkg_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")

    readme = """---
license: mit
task_categories:
  - time-series-forecasting
tags:
  - electricity-price-forecasting
  - probabilistic-forecasting
  - distribution-shift
  - conformal-prediction
  - aemo
size_categories:
  - 100K<n<1M
---

# AEMO Multi-Regime Probabilistic Electricity Price Forecasting Dataset (2015–2024)

Leak-free, point-in-time aligned hourly electricity price and exogenous market dataset covering three regions of the Australian National Electricity Market (**NSW1**, **QLD1**, **TAS1**) from **2015-01-01 to 2025-01-01** (`Australia/Brisbane` AEST, UTC+10), used in **`epf-drift-adaptation`**.

## Directory Layout

Unpack or download directly into `./data/` at the root of `epf-drift-adaptation`:

```text
data/
├── aemo_nem/
│   ├── nsw1_hourly.csv                         # Hourly realized RRP (AUD/MWh) & total demand (MW)
│   ├── qld1_hourly.csv
│   └── tas1_hourly.csv
└── aemo_exogenous/
    ├── {nsw1,qld1,tas1}_predispatch.npz        # Point-in-time AEMO pre-dispatch RRP, demand, generation, interchange
    ├── {nsw1,qld1,tas1}_predispatch_interconnector.npz  # Point-in-time interconnector import/export headroom
    ├── {nsw1,qld1,tas1}_pdpasa.npz             # Point-in-time PD PASA & ST PASA reserve margins & net load
    ├── predispatch_summary.json
    ├── predispatch_interconnector_summary.json
    └── raw_gas/
        └── dwgm_prices.csv                     # Victorian DWGM daily gas prices (7-day completed origin context)
```

## Chronological Split Protocol (`fair-baselines-v1` / `drift-adaptation-test-v1`)

- **`train`**: `2015-01-01` to `2022-01-01` (`61,273` hourly forecast origins per region)
- **`selection`** (`2022H1`): `2022-01-01` to `2022-07-01` (`4,321` origins)
- **`calibration`** (`2022H2` crisis drift): `2022-07-01` to `2023-01-01` (`4,393` origins)
- **`test`** (`2023–2024` held-out blind evaluation): `2023-01-01` to `2025-01-01` (`17,521` origins per region)
- **Strict Causality**: Every exogenous forecast trajectory (`predispatch`, `interconnector`, `pdpasa`) is assembled strictly from the latest AEMO run published on or before each hourly forecast origin $t$.
"""
    (pkg_dir / "README.md").write_text(readme)
    print(f"[DatasetPkg] Ready at {pkg_dir} ({total_bytes / 1e6:.1f} MB across {len(manifest_files)} files)", flush=True)
    return manifest


def _export_one_neural_ckpt(job: dict[str, Any]) -> str:
    import torch

    torch.set_num_threads(4)
    ckpt_path = Path(job["ckpt_path"])
    ref_npz = Path(job["ref_npz"])
    if ckpt_path.is_file():
        return f"CACHED {job['job_id']}"

    t0 = time.monotonic()
    tr = _load_split_cache(Path(job["split_paths"]["train"]))
    es = _load_split_cache(Path(job["split_paths"]["early_stop"]))
    warm = _load_split_cache(Path(job["split_paths"]["warmup"]))
    ev = _load_split_cache(Path(job["split_paths"]["eval_holdout"]))

    base_cfg = load_test_eval_config(CONFIG_PATH)
    cfg, lr, wd, sched = _build_model_config(base_cfg, job["backbone"], job["arch_params"])

    res = fit_neural_route3(
        job["backbone"],
        tr,
        es,
        ev,
        cfg,
        warmup_eval=warm,
        route3_params=job["route3_params"],
        seed=int(job["seed"]),
        epochs=100,
        batch_size=256,
        learning_rate=lr,
        patience=15,
        weight_decay=wd,
        lr_scheduler=sched,
        device=str(job["device"]),
        allow_test=True,
        save_checkpoint_path=ckpt_path,
    )

    with np.load(ref_npz) as zr:
        max_diff = float(np.max(np.abs(res["eval_quantiles"] - zr["eval_quantiles"])))
    if max_diff > 1e-4:
        ckpt_path.unlink(missing_ok=True)
        raise AssertionError(f"Checkpoint parity mismatch for {job['job_id']}: max_abs_diff={max_diff}")

    return f"EXPORTED {job['job_id']} dev={job['device']} max_diff={max_diff:.2e} ({time.monotonic() - t0:.1f}s)"


def _export_route1_final_booster(task: dict[str, Any]) -> str:
    import subprocess
    import sys

    out_gz = Path(task["out_gz"])
    if out_gz.is_file():
        return f"CACHED Route1 booster {task['region']}/s{task['seed']}"

    t0 = time.monotonic()
    out_gz.parent.mkdir(parents=True, exist_ok=True)
    worker_code = """
import gzip, json, sys
from pathlib import Path
import lightgbm as lgb
import numpy as np
from forecasting.drift_adaptation._lgbm_worker import compute_dual_window_weights

QUANTILES = (0.05, 0.10, 0.50, 0.90, 0.95)

task = json.loads(sys.stdin.read())
tl_dir = Path(task["tl_dir"])
meta = json.loads((tl_dir / "meta.json").read_text())
x_mmap = np.load(tl_dir / "X_flat.npy", mmap_mode="r")
y_mmap = np.load(tl_dir / "Y_scaled.npy", mmap_mode="r")
origin_unix = np.load(tl_dir / "origin_unix.npy")
target_time_unix = np.load(tl_dir / "target_time_unix.npy")

b_origin = int(origin_unix[-1])
tr_idx = np.flatnonzero(target_time_unix[:, -1] <= b_origin - 86400)
tr_idx = tr_idx[origin_unix[tr_idx] >= b_origin - int(task["window_long_days"]) * 86400]
w_tr = compute_dual_window_weights(
    origin_unix[tr_idx],
    b_origin,
    tau_slow_days=float(task["tau_slow_days"]),
    tau_fast_days=float(task["tau_fast_days"]),
    alpha_fast=float(task["alpha_fast"]),
    min_weight=float(task["min_weight"]),
)
x_tr = np.ascontiguousarray(x_mmap[tr_idx], dtype=np.float32)
y_tr_all = np.asarray(y_mmap[tr_idx], dtype=np.float64)
selected_rounds = [int(x) for x in task["selected_rounds"]]
lgb_params = dict(task["lgb_params"])
ds_params = {
    "max_bin": 255,
    "min_data_in_leaf": int(lgb_params.get("min_child_samples", 20)),
    "feature_pre_filter": False,
    "force_col_wise": True,
    "verbose": -1,
}
dtrain = lgb.Dataset(x_tr, label=y_tr_all[:, 0], weight=w_tr, params=ds_params, free_raw_data=True).construct()
models_str = {}
for h in range(int(meta["horizon"])):
    if h > 0:
        dtrain.set_label(y_tr_all[:, h])
    h_dict = {}
    n_rounds = int(selected_rounds[h])
    for q_idx, q_lvl in enumerate(QUANTILES):
        p = {
            "objective": "quantile",
            "alpha": float(q_lvl),
            "verbosity": -1,
            "force_col_wise": True,
            "num_threads": int(task["num_threads"]),
            "seed": int(task["seed"]) + h * 100 + q_idx,
            "bagging_seed": int(task["seed"]) + h * 100 + q_idx + 1,
            "feature_fraction_seed": int(task["seed"]) + h * 100 + q_idx + 2,
            **lgb_params,
        }
        if float(p.get("subsample", 1.0)) < 1.0 and "subsample_freq" not in p:
            p["subsample_freq"] = 1
        booster = lgb.train(p, dtrain, num_boost_round=n_rounds)
        h_dict[f"q{int(round(q_lvl * 100)):02d}"] = booster.model_to_string()
    models_str[f"h{h:02d}"] = h_dict

payload = {
    "region": task["region"],
    "seed": int(task["seed"]),
    "config_name": "roll42_balanced",
    "snapshot_origin_unix": b_origin,
    "selected_rounds": selected_rounds,
    "target_mean": float(meta["target_mean"]),
    "target_std": float(meta["target_std"]),
    "preprocessing_hash": str(meta["preprocessing_hash"]),
    "boosters": models_str,
}
out_gz = Path(task["out_gz"])
tmp_gz = out_gz.with_suffix(".gz.tmp")
with gzip.open(tmp_gz, "wt", encoding="utf-8") as f:
    json.dump(payload, f)
tmp_gz.replace(out_gz)
"""
    env = dict(os.environ, OMP_NUM_THREADS=str(task["num_threads"]), MKL_NUM_THREADS=str(task["num_threads"]))
    subprocess.run(
        [sys.executable, "-c", worker_code],
        input=json.dumps(task),
        text=True,
        check=True,
        env=env,
    )
    return f"EXPORTED Route1 booster {task['region']}/s{task['seed']} ({time.monotonic() - t0:.1f}s)"


def build_model_package(pkg_dir: Path, devices: list[str], eval_dir: Path = DEFAULT_OUT_DIR) -> dict[str, Any]:
    pkg_dir.mkdir(parents=True, exist_ok=True)
    frozen = verify_and_load_frozen_selections()
    r3_cfg = frozen["route3"]
    arch_params_map, _ = _load_backbone_params(("full", "patchtst", "dlinear"))

    # 1. Copy frozen Stage-1 JSONs, test_results.json, and audit ledger
    cfg_out = pkg_dir / "frozen_configs"
    cfg_out.mkdir(parents=True, exist_ok=True)
    for k, p in FROZEN_PATHS.items():
        _copy_if_needed(p, cfg_out / p.name)
    for reg in REGIONS:
        for bb in ("lightgbm", "xgboost", "dlinear", "patchtst", "timexer", "full"):
            fb_p = FAIR_DEV_ROOT / reg / bb / "frozen_best.json"
            if fb_p.is_file():
                _copy_if_needed(fb_p, cfg_out / "backbone_hpo" / reg / f"{bb}_frozen_best.json")

    _copy_if_needed(eval_dir / "test_results.json", pkg_dir / "evaluation" / "test_results.json")
    _copy_if_needed(Path("docs/research/drift_adaptation_test_ledger.json"), pkg_dir / "evaluation" / "drift_adaptation_test_ledger.json")
    _copy_if_needed(Path("docs/research/drift_adaptation_test_result_20261205.md"), pkg_dir / "evaluation" / "drift_adaptation_test_result_20261205.md")

    # 2. Export all 36 neural .pt checkpoints across GPUs and verify prediction parity
    split_cache_dir = eval_dir / "split_cache"
    neural_arms = [
        ("DualTimesField_GlobalZ", "full", None),
        ("DualTimesField_R3", "full", dict(r3_cfg["full"]["R3_Winner"]["params"])),
        ("PatchTST_R3", "patchtst", dict(r3_cfg["patchtst"]["R3_Winner"]["params"])),
        ("DLinear_R3", "dlinear", dict(r3_cfg["dlinear"]["R3_Winner"]["params"])),
    ]
    jobs: list[dict[str, Any]] = []
    for arm_id, bb, r3_params in neural_arms:
        for reg in REGIONS:
            s_paths = {r: str(split_cache_dir / f"{reg}_{r}.npz") for r in ("train", "early_stop", "warmup", "eval_holdout")}
            for seed in SEEDS:
                jobs.append(
                    {
                        "job_id": f"{arm_id}/{reg}/s{seed}",
                        "backbone": bb,
                        "arch_params": arch_params_map[(reg, bb)],
                        "route3_params": r3_params,
                        "seed": seed,
                        "split_paths": s_paths,
                        "ref_npz": str(eval_dir / "raw_neural" / arm_id / reg / f"seed{seed}.npz"),
                        "ckpt_path": str(pkg_dir / "checkpoints" / "neural" / arm_id / reg / f"seed{seed}.pt"),
                    }
                )

    pending = [j for j in jobs if not Path(j["ckpt_path"]).is_file()]
    print(f"[ModelPkg] Neural .pt checkpoints: total={len(jobs)}, cached={len(jobs) - len(pending)}, pending={len(pending)}", flush=True)
    if pending:
        bb_cost = {"full": 0, "patchtst": 1, "dlinear": 2}
        pending.sort(key=lambda x: (bb_cost.get(str(x["backbone"]), 3), str(x["job_id"])))
        ctx = mp.get_context("spawn")
        pools = [(dev, ctx.Pool(processes=1)) for dev in devices]
        sq: queue.Queue[tuple[str, Any]] = queue.Queue()
        for sl in pools:
            sq.put(sl)

        def _run_j(j: dict[str, Any]) -> str:
            dev, pl = sq.get()
            try:
                return pl.apply(_export_one_neural_ckpt, (dict(j, device=dev),))
            finally:
                sq.put((dev, pl))

        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(pools)) as ex:
                futs = [ex.submit(_run_j, j) for j in pending]
                for idx, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                    print(f"[NeuralCkpt {idx}/{len(pending)}] {fut.result()}", flush=True)
        finally:
            for _, pl in pools:
                pl.close()
                pl.join()

    # 3. Export Route 1 final LightGBM 24h x 5q booster ensembles (NSW1 s2026 + QLD1/TAS1 s2026..2028)
    r1_params = dict(frozen["route1"]["R1_Winner"]["params"])
    r1_tasks: list[dict[str, Any]] = []
    for reg in REGIONS:
        fb_lgb = json.loads((FAIR_DEV_ROOT / reg / "lightgbm" / "frozen_best.json").read_text())["params"]
        is_det = float(fb_lgb.get("subsample", 1.0)) == 1.0 and float(fb_lgb.get("colsample_bytree", 1.0)) == 1.0
        seeds_use = (SEEDS[0],) if is_det else SEEDS
        for seed in seeds_use:
            r1_npz = eval_dir / "raw_route1" / f"{reg}_s{seed}_roll42_balanced.npz"
            with np.load(r1_npz) as zr1:
                sel_rounds = [int(x) for x in zr1["selected_rounds"].tolist()]
            r1_tasks.append(
                {
                    "region": reg,
                    "seed": seed,
                    "tl_dir": str(eval_dir / "r1_cache" / reg / "t_2015_2024"),
                    "lgb_params": fb_lgb,
                    "selected_rounds": sel_rounds,
                    "window_long_days": r1_params["window_long_days"],
                    "tau_slow_days": r1_params["tau_slow_days"],
                    "tau_fast_days": r1_params["tau_fast_days"],
                    "alpha_fast": r1_params["alpha_fast"],
                    "min_weight": r1_params["min_weight"],
                    "num_threads": 8,
                    "out_gz": str(pkg_dir / "checkpoints" / "route1_lgbm" / reg / f"seed{seed}_final_boosters.json.gz"),
                }
            )
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(7, len(r1_tasks))) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(_export_route1_final_booster, t) for t in r1_tasks]):
            print(f"[Route1Ckpt] {fut.result()}", flush=True)

    # 4. Package formal 2023-2024 test prediction .npz archives (1 consolidated file per region, all 14 methods x 3 seeds)
    preds_src = eval_dir / "predictions"
    preds_dst = pkg_dir / "predictions_2023_2024"
    preds_dst.mkdir(parents=True, exist_ok=True)
    our_methods = (
        "DLinear_R3",
        "DLinear_R3+LS-ACI",
        "PatchTST_R3",
        "PatchTST_R3+LS-ACI",
        "DualTimesField_GlobalZ",
        "DualTimesField_GlobalZ+LS-ACI",
        "DualTimesField_R3",
        "DualTimesField_R3+LS-ACI",
        "Route1_RollLGBM",
        "Route1_RollLGBM+LS-ACI",
        "Unified_Full_NoACI",
        "Unified_DLinear+LS-ACI",
        "Unified_Full+LS-ACI",
        "Unified_PatchTST+LS-ACI",
    )
    for reg in REGIONS:
        out_reg_npz = preds_dst / f"{reg}_test_predictions.npz"
        if out_reg_npz.is_file():
            continue
        reg_payload: dict[str, np.ndarray] = {}
        for m_idx, mid in enumerate(our_methods):
            for s_idx, seed in enumerate(SEEDS):
                src_f = preds_src / reg / mid / f"seed{seed}.npz"
                with np.load(src_f) as zp:
                    if m_idx == 0 and s_idx == 0:
                        reg_payload["actual"] = np.asarray(zp["actual"], dtype=np.float64)
                        reg_payload["origin_unix"] = np.asarray(zp["origin_unix"], dtype=np.int64)
                        reg_payload["target_time_unix"] = np.asarray(zp["target_time_unix"], dtype=np.int64)
                        reg_payload["quantile_levels"] = np.asarray(zp["quantile_levels"], dtype=np.float64)
                    reg_payload[f"{mid}__seed{seed}"] = np.asarray(zp["quantiles"], dtype=np.float32)
        tmp_np = out_reg_npz.with_suffix(".npz.tmp")
        with open(tmp_np, "wb") as f:
            np.savez_compressed(f, **reg_payload)
        tmp_np.replace(out_reg_npz)
    print("[ModelPkg] Packed regional 2023-2024 test prediction archives (14 methods x 3 seeds x 3 regions)", flush=True)

    # 5. Write model card README.md and manifest_sha256.json
    model_readme = """---
license: mit
library_name: pytorch
tags:
  - time-series-forecasting
  - electricity-price-forecasting
  - probabilistic-forecasting
  - conformal-prediction
  - lightgbm
  - drift-adaptation
---

# Orthogonal Multi-Layer Drift Adaptation Models & Checkpoints (`epf-drift-adaptation-v1`)

Trained model checkpoints, fitted `RobustAnchorTransform` local normalizer states, Route-1 dual-window weighted LightGBM quantile boosters, pre-registered Stage-1 frozen hyperparameter configs, and one-shot `2023–2024` test-split probabilistic predictions across **NSW1**, **QLD1**, and **TAS1** (3 seeds: `2026`, `2027`, `2028`).

## Contents

- `checkpoints/neural/{DLinear_R3,PatchTST_R3,DualTimesField_R3,DualTimesField_GlobalZ}/{NSW1,QLD1,TAS1}/seed{2026,2027,2028}.pt`
  - Contains `model_state_dict`, fitted `transform_state` (`RobustAnchorTransform.from_dict(...)`), `route3_params`, and `best_epoch` (verified `< 1e-4` AUD/MWh exact match with one-shot evaluation outputs).
- `checkpoints/route1_lgbm/{NSW1,QLD1,TAS1}/seed*_final_boosters.json.gz`
  - Contains 24-horizon × 5-quantile (`0.05, 0.10, 0.50, 0.90, 0.95`) LightGBM booster ensembles (`roll42_balanced`).
- `frozen_configs/`
  - Pre-2023 frozen selection files (`route1_selection_frozen_20261204.json`, `route2_selection_frozen_20261204.json`, `route3_selection_frozen_20261205.json`) and per-region HPO backbone configs.
- `predictions_2023_2024/{NSW1,QLD1,TAS1}_test_predictions.npz` & `evaluation/test_results.json`
  - Complete one-shot `2023–2024` test predictions (`17,521` origins × `24` horizons × `5` quantiles per region across all 14 ablation & unified variants × 3 seeds) and paired 7-day block bootstrap evaluation results.
"""
    (pkg_dir / "README.md").write_text(model_readme)

    manifest_files: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    for f in sorted(pkg_dir.rglob("*")):
        if f.is_file() and f.name != "manifest_sha256.json":
            rel = str(f.relative_to(pkg_dir))
            sz = int(f.stat().st_size)
            total_bytes += sz
            manifest_files[rel] = {"size_bytes": sz, "sha256": _sha256_file(f)}

    manifest = {
        "model_bundle_id": "epf-drift-adaptation-v1",
        "total_bytes": total_bytes,
        "file_count": len(manifest_files),
        "files": manifest_files,
    }
    (pkg_dir / "manifest_sha256.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[ModelPkg] Ready at {pkg_dir} ({total_bytes / 1e6:.1f} MB across {len(manifest_files)} files)", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pkg-root", type=Path, default=HF_PKG_ROOT)
    parser.add_argument("--gpus", type=int, nargs="*", default=[0, 1, 2, 4, 5, 7])
    args = parser.parse_args()

    import torch

    devices = (
        [f"cuda:{g}" for g in args.gpus if g < torch.cuda.device_count()]
        if torch.cuda.is_available() and args.gpus
        else ["cpu"]
    )
    if not devices:
        devices = ["cpu"]

    build_dataset_package(args.pkg_root / "aemo-epf-2015-2024")
    build_model_package(args.pkg_root / "epf-drift-adaptation-v1", devices)
    print("[DONE] Both Hugging Face dataset & model packages built and verified!", flush=True)


if __name__ == "__main__":
    main()
