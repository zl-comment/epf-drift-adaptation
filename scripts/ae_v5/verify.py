"""Audit a Mac mirror, export only aggregates. No training and no test-time optimization."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import subprocess
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "docs/research/ae_v4"
DOC = ROOT / "docs/research/ae_v5"
BASE = "87849055cd108f7f077b8e4cd348940c84cad02e"
NAMES = ("dlinear","full","patchtst")
REGIONS = ("NSW1","QLD1","TAS1")
SEEDS = (2026,2027,2028)
PARTS = ["dispatch","feedback","states","region","nyiso","anchor"]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1048576),b""):
            h.update(chunk)
    return h.hexdigest()


def get(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def one(table, **filters):
    result = [r for r in table if all(r[k]==str(v) for k,v in filters.items())]
    if len(result)!=1:
        raise AssertionError((filters,len(result)))
    return result[0]


def near(x,y):
    np.testing.assert_allclose(float(x),float(y),atol=1e-6,rtol=1e-8)


def verify_sources(out, doc):
    commits = {}
    for f in [out/"fit_source.json", *(out/p/"source.json" for p in PARTS),
              out/"nyiso/spread_source.json", *sorted(out.glob("balance*/source.json"))]:
        info = get(f)
        if info["base"]!=BASE or info["branch"]!="research/ae-v5-mechanisms-20261222":
            raise ValueError("Wrong research base")
        if hashlib.sha256(json.dumps(info["files"],sort_keys=True).encode()).hexdigest()!=info["fingerprint"]:
            raise ValueError("Fingerprint changed")
        commits[str(f.relative_to(out))] = [info["commit"],info["fingerprint"]]
        if info["commit"] not in doc:
            archive = subprocess.check_output(["git","archive",info["commit"],"src","configs",
                       "forecasting","scripts"],cwd=ROOT)
            import tarfile
            with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
                doc[info["commit"]] = {m.name:hashlib.sha256(tar.extractfile(m).read()).hexdigest()
                    for m in tar if m.isfile()}
        for k,digest in info["files"].items():
            if "/" in k and doc[info["commit"]].get(k)!=digest:
                raise ValueError((f,k))
            if "/" not in k:
                if k.startswith(("route1_","route3_")):
                    external = out.parents[1]/"ae_v2_20261216_0313d20/archive/frozen_configs"/k
                elif k=="manifest.json":
                    external = out.parent/"nyiso"/k
                elif k.endswith("_group.json"):
                    external = out/"states"/k
                elif k=="source.json":
                    external = out/("dispatch" if f.parent.name=="region" else "nyiso")/k
                else:
                    raise ValueError("Unknown dependency "+k)
                if sha(external)!=digest:
                    raise ValueError(external)
        for k,digest in info.get("panels",{}).items():
            if sha(f.parent/k)!=digest:
                raise ValueError(k)
        for k,digest in info.get("masks",{}).items():
            if sha(f.parent/f"{k}_mask.npz")!=digest:
                raise ValueError(k)
    return commits


def validate(root):
    out = root/"out"
    if subprocess.run(["git","diff","--quiet",BASE,"--","paper/applied_energy_v4"],cwd=ROOT).returncode:
        raise ValueError("V4 modified")
    original = sha(ROOT/"paper/applied_energy_v4/main_zh.pdf")
    if original!="c75bc31fba4fef67c6cbc130113960b2281e7b895d94159aabaea56f7b74dd28":
        raise ValueError("V4 hash")
    stamps = verify_sources(out,{})
    if len(list((out/"fits").glob("*.npz")))!=18:
        raise ValueError("Missing fits")
    tag = get(out/"fit_source.json")["fingerprint"]
    for f in (out/"fits").glob("*.npz"):
        meta = get(f.with_suffix(".json"))
        if meta["spec"]["source"]!=tag or sha(f)!=meta["sha256"]:
            raise ValueError(f)
        with np.load(f) as z:
            q = z["quantiles"]
            if q.shape!=(17521,24,5) or not np.isfinite(q).all() or (np.diff(q,axis=-1)<0).any():
                raise ValueError("Invalid new predictions")
            np.testing.assert_array_equal(np.diff(z["origin_unix"]),3600)
    for key,spec in get(root/"nyiso/manifest.json").items():
        if sha(root/"nyiso"/key)!=spec["sha256"]:
            raise ValueError(key)
    ny = out/"nyiso"
    if sha(ny/"inputs.npz")!=get(ny/"source.json")["aligned"]:
        raise ValueError("NYISO input")
    nyfits = [*ny.glob("net_*.npz"), *ny.glob("tree_*.npz")]
    if len(nyfits)!=21:
        raise ValueError("Incomplete NY model grid")
    for f in nyfits:
        meta = get(f.with_suffix(".json"))
        if sha(f)!=meta["sha256"]:
            raise ValueError(f)
        for first,begin,last,end,n in meta.get("refits",[]):
            if not (begin>=first-730 and last<=first-2 and first<=end<first+42 and n>0):
                raise ValueError("Tree maturity")
    if not all(int(r["days"])==364 for r in rows(ny/"direct.csv")):
        raise ValueError("External grid")
    audit = {"base":BASE,"v4_sha256":original,"runs":stamps,
             "australian_new_fits":18,"new_york_networks":18,"new_york_tree_paths":3}
    replica = out/"balance_1_uncapped/TAS1_patchtst_uncapped.npz"
    if replica.exists():
        a = out/"fits"/replica.name
        if sha(replica)!=get(replica.with_suffix(".json"))["sha256"]:
            raise ValueError("Incomplete duplicate")
        with np.load(a) as official, np.load(replica) as other:
            diff = np.max(abs(official["quantiles"]-other["quantiles"]))
            audit["duplicate_max_abs_diff"] = float(diff)
            audit["duplicate_sha256"] = sha(replica)
            # Only the original process is included in the estimate.
            np.testing.assert_array_equal(official["origin_unix"],other["origin_unix"])
    old_cash = get(OLD/"economics/values.json")
    old_scores = get(OLD/"frozen/values.json")
    old_fit = get(OLD/"fitted/values.json")
    cash = rows(out/"dispatch/effects.csv")
    feedback = rows(out/"feedback/results.csv")
    anchor = rows(out/"anchor/effects.csv")
    groups = rows(out/"region/groups.csv")
    comparison = rows(OLD/"frozen/paired.csv")
    for m in NAMES:
        for hour in ("0","4"):
            def point(k):
                return one(cash,model=m,clock=hour,region="mean",block=0,contrast=k)
            for key in ("annual","purchases","sales","wear","buy_hours","sell_hours","charge","discharge"):
                diff = float(point("total")[key])
                near(diff,float(point("plan_7")[key])-float(point("plan_0")[key]))
                near(diff,sum(float(point("shap_"+x)[key]) for x in ("center","upper","lower")))
                near(diff,sum(float(point("effect_"+str(x))[key]) for x in range(1,8)))
                if hour=="0" and key in old_cash["base__tree"]:
                    near(point("plan_0")[key],old_cash["base__tree"][key])
                    near(point("plan_7")[key],old_cash["base__"+m][key])
        for arm,tag in (("prior",m+"__prior"),("1",m+"_50__all")):
            rec = one(feedback,model=m,group=arm,region="mean",block=0,vs="level")
            for key in ("qs","mae","c80","low","high","p90","p95","width"):
                near(rec[key],old_scores[tag]["w80" if key=="width" else key])
        for b in (7,14):
            for metric in ("qs","c80","low","high","p95","width"):
                c = one(comparison,model=m+"__prior",reference="tree__prior",days=b,
                        metric="w80" if metric=="width" else metric)
                for stat in ("low95","high95"):
                    got = one(feedback,model=m,group="prior",vs="tree_prior",region="mean",
                              block=b,statistic=stat)
                    near(got[metric],c[stat])
        for arm,name in (("bounded","both"),("compress","compress")):
            row = one(anchor,model=m,channel="blend",group="all",arm=arm,vs="level",region="mean",block=0)
            near(row["qs"],old_fit[f"{m}_{name}_roll__all"]["qs"])
    for r in REGIONS:
        with np.load(out/"states"/(r+"_mask.npz")) as z:
            a = z["actual"][::24].any(1)
            b = z["prior"][::24].any(1)
            near(one(groups,region=r,state="all")["realized_high_days"],a.sum())
            near(one(groups,region=r,state="prior")["days"],b.sum())
            near(one(groups,region=r,state="prior")["realized_high_days"],(a&b).sum())
    audit["checks"] = ["frozen 731-day operating cash and all component identities",
      "three-seed cold calibration and predispatch prior-group levels and 7/14 day intervals",
      "matched seed 2026 bounded and input-compressed baselines", "regional calendar-day risk counts",
      "NYISO archives, model hashes, rolling maturity, 364-day evaluation",
      "source digests vs git, intermediate panel digests, V4 untouched"]
    return audit


def export(root,audit):
    out = root/"out"
    aggregates = []
    for k in PARTS:
        aggregates.extend(sorted((out/k).glob("*.csv")))
        aggregates.extend(sorted((out/k).glob("*source.json")))
    aggregates.extend(sorted((out/"states").glob("*_group.json")))
    aggregates.extend([out/"fit_source.json"])
    for file in aggregates:
        target = DOC/file.relative_to(out)
        target.parent.mkdir(exist_ok=True,parents=True)
        target.write_text(file.read_text())
    (DOC/"nyiso/manifest.json").write_text((root/"nyiso/manifest.json").read_text())
    for key,folder in (("australia","fits"),("new_york","nyiso")):
        records = {f.stem:get(f) for f in sorted((out/folder).glob("*.json")) if not f.name.endswith("source.json")}
        (DOC/(key+"_fits.json")).write_text(json.dumps(records,indent=2,allow_nan=False)+"\n")
    (DOC/"verified.json").write_text(json.dumps(audit,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mirror",type=Path)
    parser.add_argument("--export",action="store_true")
    args = parser.parse_args()
    result = validate(args.mirror)
    if args.export:
        export(args.mirror,result)
    print("Verified",len(result["runs"]),"run manifests and",len(result["checks"]),"audit groups")
