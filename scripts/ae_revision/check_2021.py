"""Validate complete 2021 controls on server93 without reading any test labels.

Run with summary JSON paths under the server's out/ directory. Check raw files,
scores and regional aggregation independently of the fitting entry points.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REGIONS = ("NSW1", "QLD1", "TAS1")
AEST = timezone(timedelta(hours=10))
START = int(datetime(2021, 1, 1, tzinfo=AEST).timestamp())
LEVELS = np.array([0.05, 0.10, 0.50, 0.90, 0.95])


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check(summary, reference):
    data = json.loads(summary.read_text())
    is_trial = "trial" in data
    if is_trial:
        require(data["status"] == "complete" and data["fold"] == "2021" and data["trial"] == 0
                and data["seed"] == 2026 and data["hpo"] is False, "Incomplete or tuned control")
        models = data["macro"]
        require(set(models) == set(data["params"]), "Incomplete model set")
    else:
        s = data["selection"]
        require(s["folds"] == ["2021"] and s["arms"] == ["global"] and s["seeds"] == [2026]
                and tuple(s["regions"]) == REGIONS, "Unexpected retrospective design")
        models = {m: data["results"]["2021/" + m]["global"]["mean"] for m in s["models"]}
    identity = hashlib.sha256(json.dumps(data["source_sha256"], sort_keys=True).encode()).hexdigest()
    for model, macro in models.items():
        folder = summary.parent / model if is_trial else summary.parent / "2021" / model / "global"
        scores = []
        for region in REGIONS:
            path = folder / f"{region}_s2026.npz"
            record = json.loads(path.with_suffix(".json").read_text())
            design = record["design"]
            require((design["model"], design["region"], design["seed"], design["fold"])
                    == (model, region, 2026, "2021"), f"Wrong cell {path}")
            require(design["source_fingerprint"] == identity, f"Inconsistent sources {path}")
            if is_trial:
                require(design["params"] == data["params"][model] and not design["hpo"]
                        and design["trial"] == 0, f"Not the untuned control {path}")
            else:
                require(design["arm"] == "global", f"Unexpected input transformation {path}")
            require(hashlib.sha256(path.read_bytes()).hexdigest() == record["predictions_sha256"],
                    f"Forecast hash mismatch {path}")
            with np.load(path, allow_pickle=False) as z:
                q, y = z["quantiles"], z["actual"]
                origins = START + np.arange(8737) * 3600
                np.testing.assert_array_equal(z["origin_unix"], origins)
                np.testing.assert_array_equal(z["target_time_unix"], origins[:, None] + np.arange(24) * 3600)
                np.testing.assert_allclose(z["quantile_levels"], LEVELS, rtol=1e-7)
                np.testing.assert_array_equal(reference.setdefault(region, y), y)
            require(q.shape == (8737, 24, 5) and y.shape == (8737, 24)
                    and np.isfinite(q).all() and np.isfinite(y).all() and (np.diff(q) >= 0).all(),
                    f"Invalid forecast {path}")
            err = y[..., None] - q
            qs = float(2 * np.mean(np.where(err < 0, LEVELS - 1, LEVELS) * err))
            np.testing.assert_allclose(qs, record["metrics"]["qs"], rtol=1e-10)
            scores.append(qs)
        np.testing.assert_allclose(np.mean(scores), macro["qs"], rtol=1e-10)
        print(model, "NSW1/QLD1/TAS1", *scores, "macro", macro["qs"], "source", identity)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        raise SystemExit("Supply one or more 2021 summary JSON paths")
    reference = {}
    for name in sys.argv[1:]:
        check(Path(name), reference)
