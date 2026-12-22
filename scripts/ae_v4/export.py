"""Validate a private run mirror and export only the paper's numerical summaries.

Run after scripts.ae_v4.verify on server93. No model fitting or data downloads.
"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REGIONS = ("NSW1", "QLD1", "TAS1")
PHASES = ("frozen", "economics", "q1", "fitted")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(path, expected):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(buf)
    if digest.hexdigest() != expected:
        raise ValueError(f"Digest mismatch for {path}")


def check_code(path):
    spec = read(path)
    hashes = spec.get("code", spec.get("sources_sha256"))
    if not hashes:
        raise ValueError(f"Missing code provenance for {path}")
    for name, sha in hashes.items():
        check(ROOT / name, sha)


def export(base, target, phases):
    out = base / "out"
    results = out / "results"
    period = base / "period"
    forecast = period / "forecast"
    saved = {}

    def take(folder, path):
        # Converting CSV line endings leaves all digits unchanged.
        saved[folder + "/" + path.name] = path.read_text(encoding="utf-8")

    for phase in phases:
        verified = results / f"verified_{phase}.json"
        check(Path(__file__).with_name("verify.py"), read(verified)["verifier"])
        take("validation", verified)
        source = period / "result" if phase == "q1" else results / phase
        check_code(source / "source.json")
        files = ["values.json", "paired.csv", "source.json"]
        if phase == "q1":
            files += ["regional.json", "prediction_sha.json"]
            check_code(forecast / "training.json")
            training = read(forecast / "training.json")
            check(period / "dataset.json", training["dataset_sha"])
            check(ROOT / "scripts/ae_revision/tree.py", training["tree_sha"])
            take("validation", forecast / "training.json")
            for region in REGIONS:
                take("validation", forecast / f"{region}_setup.json")
            for name in ("dataset.json", "raw_sha.json", "sources.json", "overlap.json"):
                take("validation", period / name)
            paths = read(source / "prediction_sha.json")
            # Input tensors are verified on the server and not mirrored.
            wanted = {f"{r}_{k}.npz" for r in REGIONS
                      for k in ("0", "1", "2", "dlinear", "full", "patchtst")}
            wanted |= {f"final_{r}_{k}.npz" for r in REGIONS
                       for k in ("tree", "dlinear", "full", "patchtst")}
            for name in sorted(wanted):
                check(forecast / name, paths[name])
        else:
            files.append("panels.json")
            panels = read(source / "panels.json")
            if len(panels) != (3 if phase == "fitted" else 9):
                raise ValueError(f"Incomplete {phase} panels")
            for name, sha in panels.items():
                check(out / phase / name, sha)
            if phase == "frozen":
                files += ["lead.csv", "groups.json"]
        for name in files:
            take(phase, source / name)

    if "fitted" in phases:
        check_code(out / "fit_source.json")
        fingerprint = read(out / "fit_source.json")["fingerprint"]
        take("alignment", out / "fit_source.json")
        controls = {}
        for region in REGIONS:
            take("alignment", out / f"{region}.json")
            arms = [("lightgbm", "global")]
            arms += [(model, arm)
                     for model in ("full", "patchtst", "dlinear")
                     for arm in ("plain", "anchor", "compress", "global")
                     if (model, arm) != ("full", "global")]
            for model, arm in arms:
                name = f"{region}_{model}_{arm}"
                path = out / "fits" / f"{name}.json"
                result = read(path)
                spec = result["spec"]
                if (spec["region"], spec["model"], spec["arm"], spec["seed"], spec["source"]) != (
                        region, model, arm, 2026, fingerprint):
                    raise ValueError(f"Incorrect metadata for {name}")
                check(path.with_suffix(".npz"), result["sha256"])
                controls[name] = {k: result[k] for k in ("spec", "sha256", "metrics", "metadata")}
        saved["alignment/controls.json"] = json.dumps(
            controls, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False
        ) + "\n"

    for name, data in saved.items():
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists() or path.read_bytes() != data.encode("utf-8"):
            path.write_text(data, encoding="utf-8")
    print("Verified and exported", len(saved), "files for", ", ".join(phases))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mirror", type=Path)
    parser.add_argument("--dest", type=Path, default=ROOT / "docs/research/ae_v4")
    parser.add_argument("--phases", choices=PHASES, nargs="+", default=PHASES)
    args = parser.parse_args()
    export(args.mirror, args.dest, args.phases)
