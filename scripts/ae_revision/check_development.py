"""Check completed historical runs without training or opening the main test set.

Run on the experiment host with the job root containing repo/, out/ and logs/.
Emit a summary only after verifying every expected cell against its saved arrays.
"""
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

REGIONS = ("NSW1", "QLD1", "TAS1")
FOLDS = {"2021": ("2021-01-01", 8737), "2022H2": ("2022-07-01", 4393)}
ARMS = ("global", "revin", "plain", "anchor", "compress", "both")
KERNELS = ("dual", "short180", "slow540", "uniform")
LEVELS = np.array([.05, .10, .50, .90, .95])
DAY = 86400
AEST = timezone(timedelta(hours=10))


def read(path):
    return json.loads(path.read_text())


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, where):
    if not ok:
        raise ValueError(f"Incomplete or inconsistent run at {where}")


def start(fold):
    return int(datetime.fromisoformat(FOLDS[fold][0]).replace(tzinfo=AEST).timestamp())


def average(rows):
    require(set(rows) == set(REGIONS), "region set")
    return {k: sum(rows[reg][k] for reg in REGIONS) / 3 for k in rows[REGIONS[0]]}


def compare(values, recorded):
    for k, value in values.items():
        np.testing.assert_allclose(value, recorded[k], rtol=1e-7, atol=1e-9, err_msg=k)


def check_arrays(z, fold, reg, labels, key="quantiles"):
    n = FOLDS[fold][1]
    origins = start(fold) + 3600 * np.arange(n)
    np.testing.assert_array_equal(z["origin_unix"], origins)
    np.testing.assert_array_equal(z["target_time_unix"], origins[:, None] + 3600 * np.arange(24))
    if key == "quantiles":
        np.testing.assert_allclose(z["quantile_levels"], LEVELS)
    y, q = z["actual"], z[key]
    require(y.shape == (n, 24) and q.shape == (n, 24, 5), (reg, fold, key))
    require(np.isfinite(y).all() and np.isfinite(q).all() and (np.diff(q) >= 0).all(), z.files)
    np.testing.assert_array_equal(labels.setdefault((fold, reg), y), y)
    error = y[..., None] - q
    scores = dict(qs=float(2 * np.mean(np.where(error < 0, LEVELS - 1, LEVELS) * error)),
                  mae=float(np.mean(np.abs(error[..., 2]))))
    for level, i in ((80, 1), (90, 0)):
        lo, hi = q[..., i], q[..., 4-i]
        scores[f"cov{level}"] = float(np.mean((lo <= y) & (y <= hi)))
        scores[f"width{level}"] = float(np.mean(hi - lo))
    return scores


def sources(root, mapping):
    for name, expected in mapping.items():
        require(sha(root / "repo" / name) == expected, name)
    return {"files": len(mapping), "sha256": digest(mapping)}


def check_models(root, report, labels):
    splits, common = {}, {}
    for model in ("dlinear", "patchtst", "full", "xgboost"):
        is_xgb = model == "xgboost"
        folder = root / "out" / ("xgb" if is_xgb else model)
        path, = folder.glob("summary_*.json")
        run = read(path)
        identity = sources(root, run["source_sha256"])
        report["sources"][model] = identity
        arms = ("global",) if is_xgb else ARMS
        folds = ("2021",) if is_xgb else tuple(FOLDS)
        sel = run["selection"]
        require(sel["models"] == [model] and sel["seeds"] == [2026] and
                set(sel["regions"]) == set(REGIONS) and set(sel["arms"]) == set(arms)
                and tuple(sel["folds"]) == folds, path)
        for fold in folds:
            name = f"{fold}/{model}"
            groups = report["models"][name] = {}
            for arm in arms:
                rows = {}
                for reg in REGIONS:
                    file = folder / name / arm / f"{reg}_s2026.npz"
                    record = read(file.with_suffix(".json"))
                    spec = record["design"]
                    require((spec["region"], spec["fold"], spec["model"], spec["arm"], spec["seed"])
                            == (reg, fold, model, arm, 2026), file)
                    require(spec["source_fingerprint"] == identity["sha256"] and
                            sha(file) == record["predictions_sha256"], file)
                    fixed = (spec["architecture"], spec["config_sha256"], spec["training"],
                             record["details"].get("parameters"))
                    require(common.setdefault((name, reg), fixed) == fixed, file)
                    require(splits.setdefault((fold, reg), record["splits"]) == record["splits"], file)
                    transform = spec["transform"]
                    if arm not in ("global", "revin"):
                        require(transform["gamma_pd"] == (.35 if arm in ("anchor", "both") else 0)
                                and (transform["tau_price"], transform["tau_exog"]) ==
                                ((6., 4.5) if arm in ("compress", "both") else (1e30, None)), file)
                    else:
                        require(transform == (None if arm == "global" else {}), file)
                    with np.load(file, allow_pickle=False) as z:
                        rows[reg] = check_arrays(z, fold, reg, labels)
                    compare(rows[reg], record["metrics"])
                    report["counts"]["xgboost_regions" if is_xgb else "network_fits"] += 1
                scores = average(rows)
                compare(scores, run["results"][name][arm]["mean"])
                groups[arm] = {"macro": scores, "regional": rows}
    for (fold, reg), parts in splits.items():
        counts = {k: part["n"] for k, part in parts.items()}
        require(report["origins"].setdefault(fold, counts) == counts, (fold, reg))


def check_trees(root, report, labels):
    regions = {}
    for group in ("trees", "trees_other"):
        folder = root / "out" / group
        run = read(folder / "summary.json")
        opts = run["options"]
        require(opts["fold"] == "2022H2" and run["seed"] == 2026 and opts["threads"] == 16, group)
        report["sources"][group] = sources(root, run["source_sha256"])
        for key in ("kernels", "aci"):
            require(report.setdefault(key, run[key]) == run[key], group)
        for reg, saved in run["regions"].items():
            require(reg not in regions and saved == read(folder / f"{reg}.json"), reg)
            blocks = saved["block_details"]
            require(saved["n_origins"] == 4393 and saved["n_blocks"] == 5 and len(blocks) == 20
                    and {(b["variant"], b["block"]) for b in blocks} ==
                    {(k, i) for k in KERNELS for i in range(5)}, reg)
            for b in blocks:
                require(b["origin"] == start("2022H2") + b["block"] * 42 * DAY
                        and b["max_target"] <= b["origin"] - DAY, (reg, b))
            report["counts"]["tree_blocks"] += len(blocks)
            timing = saved["timing"]
            require(timing["models"] == 120 and timing["calls"] == 100 and timing["warmup"] == 5, reg)
            times = report["timing"][reg] = {"refit_s": timing["refit_s"]}
            for mode in ("raw", "with_aci"):
                samples = timing[mode]["samples_ms"]
                require(len(samples) == 100, reg)
                times[mode] = {"median_ms": float(np.median(samples)),
                               "p95_ms": float(np.percentile(samples, 95))}
                compare(times[mode], timing[mode])
            regions[reg] = {}
            with np.load(folder / f"{reg}.npz", allow_pickle=False) as z:
                for kernel in KERNELS:
                    for rule, suffix in (("raw", ""), ("ls_aci", "_aci")):
                        scores = check_arrays(z, "2022H2", reg, labels, kernel + suffix)
                        del scores["width90"]  # Not reported by the fitting script.
                        compare(scores, saved["scores"][kernel][rule])
                        regions[reg][f"{kernel}/{rule}"] = scores
    require(set(regions) == set(REGIONS), "incomplete tree runs")
    for name in regions["NSW1"]:
        rows = {reg: regions[reg][name] for reg in REGIONS}
        report["trees"][name] = {"regional": rows, "macro": average(rows)}


def check_lear(root, report, labels):
    folder = root / "out" / "lear"
    run = read(folder / "summary.json")
    protocol = read(folder / "run.json")["protocol"]
    report["sources"]["lear"] = sources(root, protocol["source_sha256"])
    require(run["all_three_regions"] and run["fold"] == "2021", folder)
    rows = {}
    for reg in REGIONS:
        path = folder / reg
        record = read(path / "result.json")
        require(len(record["weeks"]) == len(list((path / "weeks").glob("*.npz"))) == 61
                and record["n_origins"] == 8737 and record["region"] == reg, reg)
        signature = digest([protocol, record["hashes"]])
        require(signature == record["signature"], reg)
        evaluated = []
        for i, week in enumerate(record["weeks"]):
            t = start("2021") + (i - 8) * 7 * DAY
            require(t == week["start_unix"] and ("cp_rows" in week) == (i >= 8), week)
            with np.load(path / "weeks" / f"{t}.npz", allow_pickle=False) as cache:
                require(cache["signature"].item() == signature and
                        len(cache["rows"]) == week["origins"] and np.isfinite(cache["point"]).all()
                        and np.all(cache["history"][:, 1] < t), week)
                if i >= 8:
                    evaluated.append(cache["point"])
            report["counts"]["lear_weeks"] += 1
        with np.load(path / "forecasts.npz", allow_pickle=False) as z:
            np.testing.assert_array_equal(z["point"], np.concatenate(evaluated))
            rows[reg] = check_arrays(z, "2021", reg, labels)
        compare(rows[reg], record["metrics"])
        compare(rows[reg], run["per_region"][reg])
    scores = average(rows)
    compare(scores, run["macro"])
    log = (root / "logs" / "lear").read_text()
    require(log.splitlines()[-1].startswith("exit 0 "), "LEAR final exit")
    report["lear"] = {"macro": scores, "regional": rows,
                      "convergence_warning_lines": log.count("ConvergenceWarning:"),
                      "last_exit": log.splitlines()[-1]}


def verify(root):
    report = {"sources": {}, "models": {}, "origins": {}, "timing": {}, "trees": {},
              "counts": dict(network_fits=0, xgboost_regions=0, tree_blocks=0, lear_weeks=0)}
    labels = {}
    check_models(root, report, labels)
    check_trees(root, report, labels)
    check_lear(root, report, labels)
    return report


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2, sort_keys=True, allow_nan=False))
