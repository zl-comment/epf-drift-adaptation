"""Read-only audit of archived LEAR exceedances and the 20 formal QS contrasts.

Run with NumPy. No fitting, model loading or formal test invocation.
The original float64 NPZ files take precedence over compressed float32 exports.
Example: python3 audit_pairs.py --archive /path/to/epf-drift-adaptation-v1 \
    --repo /path/to/original/repo --out /path/to/new/audit
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

REGIONS = ("NSW1", "QLD1", "TAS1")
SEEDS = (2026, 2027, 2028)
TAU = np.array([.05, .10, .50, .90, .95])
N, BLOCK, B, RNG_SEED, FAMILY = 17521, 168, 20000, 2026, 20
TOL = 1e-4  # Float32 archive export vs original float64 evaluation.
CAP, FLOOR = 16600, -1000
LEAR = "Rolling-LEAR+CP"
BASELINES = {
    LEAR: "rolling_lear_cp",
    "FairHPO-Static-LGBM": "lightgbm",
    "FairHPO-Static-DLinear": "dlinear",
    "FairHPO-Static-PatchTST": "patchtst",
    "FairHPO-Static-TimeXer": "timexer",
}
EVAL = Path("outputs/drift_adaptation_eval_2023_2024")
VERIFICATION = Path("logs/forecasting/fair_baselines_test_20261203/verification.json")
RESULT_SHA = "0fcd443e860a4cd73475b484efd61bbb9995ac159f9536475ac6c4cca19d5fda"
EVENT_COLUMNS = ("region", "seed_used", "origin_unix", "target_time_unix",
                 "offset_hours", "lead_1_based", "actual", "q05", "q10", "q50",
                 "q90", "q95", "above_16600", "below_minus_16600",
                 "below_minus_1000", "cell_qs")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cell_qs(q, y):
    d = y[..., None] - q
    return 2 * np.maximum(TAU * d, (TAU - 1) * d).mean(axis=-1)


def lear_region(reg, seed, q, y, origins, loss, old, events):
    """One deterministic path per region. Keep the lower-tail diagnostics separate."""
    upper, lower = q[..., -1] > CAP, q[..., 0] < -CAP
    floor = q[..., 0] < FLOOR
    masks = {"upper": upper, "lower": lower, "absolute": upper | lower,
             "below_floor": floor, "outside_clip_range": upper | floor}
    for i, j in np.argwhere(upper | floor):
        events.append([reg, seed, int(origins[i]), int(origins[i] + j * 3600),
                       int(j), int(j + 1), float(y[i, j]), *q[i, j].tolist(),
                       int(upper[i, j]), int(lower[i, j]), int(floor[i, j]), float(loss[i, j])])
    checks = {}
    for name, mask in masks.items():
        rows, cols = np.nonzero(mask)
        record = {
            "cells": int(mask.sum()), "distinct_origins": int(len(np.unique(rows))),
            "distinct_delivery_hours": int(len(np.unique(origins[rows] + cols * 3600))),
            "qs_share": float(loss[mask].sum() / loss.sum()),
            "by_week_from_first_origin": dict(Counter(str(int(origins[i // BLOCK * BLOCK])) for i in rows)),
        }
        if old:
            record["matches_legacy_count"] = record["cells"] == old["cells_any_quantile_above_16600"]
            record["matches_legacy_qs_share"] = abs(record["qs_share"] - old["share_of_qs_from_exploded_cells"]) < 1e-8
        checks[name] = record
    clipped = cell_qs(np.clip(q, FLOOR, CAP), y)
    return {
        "seed_used": seed, "cells": int(y.size), "masks": checks,
        "above_count_by_quantile": (q > CAP).sum(axis=(0, 1)).tolist(),
        "below_count_by_quantile": (q < -CAP).sum(axis=(0, 1)).tolist(),
        "qs": float(loss.mean()), "clipped_qs": float(clipped.mean()),
        "max_q50": float(q[..., 2].max()), "min_q50": float(q[..., 2].min()),
        "legacy_count": old.get("cells_any_quantile_above_16600"),
        "legacy_qs_share": old.get("share_of_qs_from_exploded_cells"),
        "legacy_clipped_qs": old.get("capped", {}).get("market_cap_16600", {}).get("quantile_score_proxy"),
    }


def coordinates(z, origins, reference):
    require(np.array_equal(z["origin_unix"], origins), "Origin alignment failed")
    require(np.array_equal(z["target_time_unix"], origins[:, None] + np.arange(24) * 3600),
            "Delivery time alignment failed")
    require(np.array_equal(z["quantile_levels"], TAU), "Unexpected quantile levels")
    y = np.asarray(z["actual"], dtype=float)
    require(y.shape == (N, 24) and np.isfinite(y).all(), "Invalid actual prices")
    require(np.allclose(y[:-1, 1:], y[1:, :-1], atol=1e-6, rtol=0), "Inconsistent overlapping prices")
    if reference is not None:
        require(np.allclose(y, reference, atol=1e-8, rtol=0), "Actual price alignment failed")
    return y


def locate(repo, reg, model, seed):
    if model in BASELINES:
        return repo / "outputs/fair_hpo_v3_test" / reg / BASELINES[model] / f"seed{seed}.npz"
    return repo / EVAL / "predictions" / reg / model / f"seed{seed}.npz"


def score_region(args, reg, model, z, y, origins, report, legacy, events):
    """Return a seed-averaged QS path only for complete, verified inputs."""
    check = report["method_checks"][model]["regions"][reg] = {"sources": {}, "missing": []}
    paths, first_lear = [], None
    for seed in SEEDS:
        path = locate(args.repo, reg, model, seed)
        key = f"{model}__seed{seed}"
        if path.is_file():
            source = "repo/" + str(path.relative_to(args.repo))
            report["inputs_sha256"][source] = sha(path)
            with np.load(path, allow_pickle=False) as f:
                coordinates(f, origins, y)
                q = np.asarray(f["quantiles"], dtype=float)
        elif z is not None and key in z.files:
            source = f"archive/predictions_2023_2024/{reg}_test_predictions.npz#{key}"
            q = np.asarray(z[key], dtype=float)
        else:
            check["missing"].append(str(path.relative_to(args.repo)))
            continue
        check["sources"][seed] = source
        require(q.shape == (N, 24, 5) and np.isfinite(q).all(), f"Invalid quantiles in {source}")
        require(np.all(q[..., 1:] >= q[..., :-1]), f"Unsorted quantiles in {source}")
        if model == LEAR and first_lear is not None:
            require(np.array_equal(q, first_lear), f"Deterministic LEAR copies differ in {reg}")
            continue
        loss = cell_qs(q, y)
        if model == LEAR:
            first_lear = q
            report["lear"]["regions"][reg] = lear_region(
                reg, seed, q, y, origins, loss, legacy.get(reg, {}), events)
        paths.append(loss.mean(axis=1))
    if not paths or (model != LEAR and len(paths) < len(SEEDS)):
        check["status"] = "missing"
        return None
    path = np.mean(paths, axis=0)
    expected = report["method_checks"][model]["expected_by_region"][reg]
    error = float(abs(path.mean() - expected))
    check.update(status="verified" if error <= TOL else "mismatch",
                 qs=float(path.mean()), abs_error=error)
    return path if error <= TOL else None


def compare(archive, losses):
    # Common calendars and equal regional weights permit averaging before resampling.
    starts = np.arange(0, N, BLOCK)
    nb = len(starts)
    draw = np.random.default_rng(RNG_SEED).integers(0, nb, (B, nb))
    weights = np.array([np.bincount(row, minlength=nb) for row in draw], dtype=float)
    counts = weights @ np.diff(np.r_[starts, N])
    pairs = []
    for idx, (name, comp) in enumerate(archive["bootstrap_comparisons"].items(), 1):
        cand, ref, saved = comp["cand"], comp["ref"], comp["qs_diff"]
        row = {"id": idx, "label": name, "cand": cand, "ref": ref,
               "archived_qs_diff": saved["mean_diff"], "p_two_sided": None, "p_holm": None}
        pairs.append(row)
        unavailable = [m for m in (cand, ref) if m not in losses]
        if unavailable:
            row.update(status="unavailable", unavailable=unavailable)
            continue
        diff = losses[cand] - losses[ref]
        delta = float(diff.mean())
        boot = (weights @ np.add.reduceat(diff, starts)) / counts
        # The first 2,000 draws must reproduce the original archived percentile CI.
        control = [delta, *np.percentile(boot[:2000], [2.5, 97.5]).tolist()]
        expected = [saved[k] for k in ("mean_diff", "ci_low", "ci_high")]
        err = float(np.max(np.abs(np.subtract(control, expected))))
        row.update(delta_qs=delta, control_2000=control, control_max_abs_error=err)
        if saved["n_blocks"] != nb or err > TOL:
            row["status"] = "control_mismatch"
            continue
        hits = int(np.count_nonzero(np.abs(boot - delta) >= abs(delta)))
        row.update(status="verified", ci95_pointwise=np.percentile(boot, [2.5, 97.5]).tolist(),
                   exceedances=hits, p_two_sided=(hits + 1) / (B + 1))
    # Unavailable comparisons occupy the last ranks as if p=1. Keep them null in the output.
    verified = [r for r in pairs if r["status"] == "verified"]
    adjusted = 0.
    for i, row in enumerate(sorted(verified, key=lambda r: r["p_two_sided"])):
        adjusted = max(adjusted, min(1., (FAMILY - i) * row["p_two_sided"]))
        row.update(holm_multiplier=FAMILY - i, p_holm=adjusted, reject_holm_05=adjusted <= .05)
    return pairs, len(verified)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--archive", "--repo", "--out"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    summary, csv_path = args.out / "audit_pairs.json", args.out / "lear_events.csv"
    if summary.exists() or csv_path.exists():
        raise FileExistsError("Choose a fresh output directory")
    hashes = {}
    manifest = args.archive / "manifest_sha256.json"
    files = {}
    if manifest.is_file():
        hashes["archive/manifest_sha256.json"] = sha(manifest)
        files = json.loads(manifest.read_text())["files"]
    results = args.archive / "evaluation/test_results.json"
    if not results.is_file():
        results = args.repo / EVAL / "test_results.json"
    hashes["test_results.json"] = sha(results)
    require(hashes["test_results.json"] == RESULT_SHA, "Expected the original frozen test_results.json")
    archive = json.loads(results.read_text())
    comparisons = archive["bootstrap_comparisons"]
    require(len(comparisons) == FAMILY and tuple(archive["regions"]) == REGIONS
            and tuple(archive["seeds"]) == SEEDS, "Unexpected formal experiment design")
    methods = sorted({c[k] for c in comparisons.values() for k in ("cand", "ref")})
    legacy = {}
    for path in (args.repo / VERIFICATION, Path(__file__).resolve().parents[2] / VERIFICATION,
                 args.repo / "outputs/fair_hpo_v3_test/summary/rolling_explosion_diag.json"):
        if path.is_file():
            hashes[path.name] = sha(path)
            record = json.loads(path.read_text())
            legacy = record.get("rolling_explosion", record)
            break
    lear = {"regions": {}, "deterministic_copies_counted_once": True, "threshold": CAP,
            "legacy_available": bool(legacy), "legacy_file": path.name if legacy else None,
            "archived_upper_cells": archive["methods"][LEAR]["stability"]["max_exceed_16600_cells_per_seed"]}
    report = {
        "script_sha256": sha(Path(__file__)), "numpy": np.__version__, "inputs_sha256": hashes,
        "forecast_commit": archive["git_provenance"]["git_commit"],
        "audit": {"regions": REGIONS, "seeds": SEEDS, "levels": TAU.tolist(), "n_origins": N,
                  "metric": "QS, candidate minus reference", "block_hours": BLOCK,
                  "n_blocks": len(range(0, N, BLOCK)), "replicates": B, "seed": RNG_SEED,
                  "p_value": "(1 + count(abs(delta_star - delta) >= abs(delta))) / (B + 1)",
                  "family": FAMILY, "adjustment": "Holm, unavailable p=1 for ranking only",
                  "archive_abs_tolerance": TOL},
        "lear": lear, "missing_archives": [], "method_checks": {},
    }
    paths, events = {m: [] for m in methods}, []
    for model in methods:
        src = archive["methods"][model]
        report["method_checks"][model] = {
            "regions": {}, "expected_qs": src["macro_mean"]["qs"],
            "expected_by_region": {r: src["by_region"][r]["qs"] for r in REGIONS}}
    for reg in REGIONS:
        alignment = archive["alignment_audit"][reg]
        origins = alignment["test_origin_start_unix"] + np.arange(N) * 3600
        require(origins[-1] == alignment["test_origin_end_unix"] and
                origins[0] == archive["alignment_audit"][REGIONS[0]]["test_origin_start_unix"],
                "Inconsistent archived dates")
        filename = f"predictions_2023_2024/{reg}_test_predictions.npz"
        z, y = None, None
        try:
            if (args.archive / filename).is_file():
                digest = hashes["archive/" + filename] = sha(args.archive / filename)
                require(digest == files[filename]["sha256"], f"Digest mismatch: {filename}")
                z = np.load(args.archive / filename, allow_pickle=False)
                y = coordinates(z, origins, None)
            else:
                report["missing_archives"].append(filename)
                # Anchor all available files for a region to one common price trajectory.
                source = next((p for m in methods for s in SEEDS
                               if (p := locate(args.repo, reg, m, s)).is_file()), None)
                if source is not None:
                    with np.load(source, allow_pickle=False) as f:
                        y = coordinates(f, origins, None)
            for model in methods:
                loss = score_region(args, reg, model, z, y, origins, report, legacy, events)
                if loss is not None:
                    paths[model].append(loss)
        finally:
            if z is not None:
                z.close()
    losses = {}
    for model, rows in paths.items():
        check = report["method_checks"][model]
        if len(rows) != len(REGIONS):
            check["status"] = "mismatch" if any(
                v["status"] == "mismatch" for v in check["regions"].values()) else "missing"
            continue
        path = np.mean(rows, axis=0)
        check["qs"] = float(path.mean())
        check["status"] = "mismatch"
        if abs(check["qs"] - check["expected_qs"]) <= TOL:
            losses[model] = path
            check["status"] = "verified"
    lear["status"] = report["method_checks"][LEAR]["status"]
    if lear["status"] == "verified":
        rows = list(lear["regions"].values())
        lear["counts"] = {k: sum(r["masks"][k]["cells"] for r in rows) for k in rows[0]["masks"]}
        lear["matches_archived_upper"] = lear["counts"]["upper"] == lear["archived_upper_cells"]
        lear["clipped_qs"] = float(np.mean([r["clipped_qs"] for r in rows]))
        if legacy:
            lear["legacy_count"] = sum(r["legacy_count"] for r in rows)
            lear["legacy_count_and_share_matches"] = [
                k for k in lear["counts"] if all(r["masks"][k]["matches_legacy_count"]
                and r["masks"][k]["matches_legacy_qs_share"] for r in rows)]
        if not lear["matches_archived_upper"]:
            lear["status"] = "count_mismatch"
    report["pairs"], report["verified_pairs"] = compare(archive, losses)
    args.out.mkdir(parents=True, exist_ok=True)
    with csv_path.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(EVENT_COLUMNS)
        writer.writerows(events)
    report["lear_events_sha256"] = sha(csv_path)
    with summary.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Verified QS pairs {report['verified_pairs']}/{FAMILY}. LEAR {lear['status']}. {summary}")


if __name__ == "__main__":
    main()
