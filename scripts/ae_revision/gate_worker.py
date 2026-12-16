"""Prefit one pending region while the serial 2021 GateTS driver fits NSW1.

Use the exact same checkout as defaults2021.py. The driver revalidates the
result, or does the fit itself if a worker failed. Only for the existing,
completed single-cache-per-region development splits on server93.
"""
from pathlib import Path
import argparse
import fcntl
import logging
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import defaults2021 as d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--split-cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--region", choices=["QLD1", "TAS1"], required=True)
    args = p.parse_args()
    for path in (args.repo, args.split_cache, args.out):
        d.dev.assert_no_test_split_path(path.resolve())
    torch.set_num_threads(4)
    region, model = args.region, "gatets_adapter"
    sources = d.dev.source_hashes()
    driver = Path(d.__file__).resolve()
    sources[str(driver.relative_to(d.dev.ROOT))] = d.dev.digest(driver)
    source_id = d.dev.fingerprint(sources)
    params, = d.sample_trials(model, budget=1, seed=d.SEED)
    d.dev.require(params == d.DEFAULT_ANCHORS[model], "Unexpected trial")
    cache, = args.split_cache.glob(f"dev_{region}_{d.FOLD}_*.npz")
    parts = d.dev.cached_splits(args, region, d.FOLD, sources)
    d.dev.require(len(parts["eval"]) == 8737, "Incomplete 2021 split")
    # The serial driver must acquire this same lock before reaching fit_cell.
    # Refuse to prefit if the driver could already have loaded this region.
    with cache.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        d.dev.require(not (args.out / model / "NSW1_s2026.json").exists(),
                      "The serial driver has already advanced beyond NSW1")
        print("Worker SHA-256", d.dev.digest(Path(__file__)), "fit sources", source_id, flush=True)
        d.fit_cell(args, parts, region, model, params, source_id)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()
