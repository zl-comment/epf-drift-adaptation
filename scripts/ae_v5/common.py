"""Read the archived experiment without writing into it."""
import os
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from scripts.ae_revision import calibration as ca

ROOT = Path(__file__).resolve().parents[2]
BASE = "87849055cd108f7f077b8e4cd348940c84cad02e"
BRANCH = "research/ae-v5-mechanisms-20261222"
V4 = Path(os.environ["V4"]) / "out"
OUT = ROOT.parent / "out"
ARCH = Path(os.environ["AE_INPUT"]) / "verified/archive"
CONFIG = ARCH / "frozen_configs/route3_selection_frozen_20261205.json"
SEED = 2026
MODELS = ("full", "patchtst", "dlinear")


def dump(path, result):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def provenance(*files):
    paths = [Path(__file__).resolve(), Path(ca.__file__), ca.CALIBRATOR, CONFIG,
             ROOT / "scripts/ae_v4/panels.py", ROOT / "scripts/ae_revision/storage.py",
             ROOT / "scripts/ae_v4/fit.py", ROOT / "scripts/ae_revision/neural.py",
             ROOT / "scripts/run_route3_dev_validation.py", ROOT / "configs/fair_sota/fair_baseline_v1.yaml"]
    for sub in ("forecasting", "src"):
        paths.extend((ROOT / sub).rglob("*.py"))
    paths.extend(map(Path, files))
    hashes = {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name:ca.digest(p)
              for p in sorted(set(paths))}
    return dict(base=BASE, branch=BRANCH, commit=os.environ["AE_COMMIT"], files=hashes,
                fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),
                python=sys.version.split()[0], numpy=np.__version__)


def config(model):
    return json.loads(CONFIG.read_text())[model]["R3_Winner"]["params"]
