"""Decompose regional cash by midnight information. No re-tuning or model selection."""
import numpy as np
from scripts.ae_v4 import panels as p
from scripts.ae_v5 import stats
from scripts.ae_v5.common import ca, ARCH, OUT, dump, provenance


def main():
    folder = OUT/"region"
    folder.mkdir(exist_ok=True)
    paths = ca.inputs(ARCH)
    stats_rows, groups = [], {}
    summaries = []
    for r in ca.REGIONS:
        with np.load(paths[r]) as z:
            o,y = ca.read_timeline(z)
        o,y = o[::24], y[::24]
        pd,valid = p.predispatch(r,o)
        if not valid.all():
            raise ValueError("Missing midnight vintage")
        with np.load(OUT/"states"/f"{r}_mask.npz") as z:
            vol = z["wide"][::24]
            move = z["shift"][::24]
        forecast = (pd>=300).any(1)
        peak = (y>=300).any(1)
        for label, mask in (("all",np.ones(len(o),bool)),("prior",forecast),("no_prior",~forecast),
                            ("actual",peak),("no_actual",~peak),("wide",vol),("narrow",~vol),
                            ("shift",move),("stable",~move)):
            groups.setdefault(label,[]).append(mask)
            summaries.append(dict(region=r,state=label,days=int(mask.sum()),
                 realized_high_days=int((peak&mask).sum()),
                 predicted_high_days=int((forecast&mask).sum()),
                 avg_realized_spread=float(np.ptp(y[mask],axis=1).mean()),
                 avg_predicted_spread=float(np.ptp(pd[mask],axis=1).mean())))
    for name in p.NAMES:
        data = []
        for r in ca.REGIONS:
            per_seed = []
            for s in ca.SEEDS:
                with np.load(OUT/"dispatch"/f"{r}_{s}.npz") as d:
                    per_seed.append(np.column_stack([d[name+"_0_"+k][:,0] for k in
                                    ("total","shap_center","shap_upper","shap_lower")]))
            data.append(np.mean(per_seed,axis=0)/.0365)
        data = np.stack(data)
        for group, masks in groups.items():
            keep = np.stack(masks)
            selected = np.concatenate([keep[...,None],data*keep[...,None]],axis=2)
            stats.report(stats_rows,selected,["net","center","upper","lower"],
                         dict(model=name,state=group),intervals=keep.sum(1).min()>=50)
        for a,b in (("prior","no_prior"),("actual","no_actual"),("wide","narrow"),("shift","stable")):
            reduced = sum(np.stack(groups[k])[:,:,None]*data for k in (a,b))
            np.testing.assert_allclose(reduced,data,rtol=0,atol=1e-8)
    ca.write_csv(folder/"groups.csv",summaries)
    ca.write_csv(folder/"contributions.csv",stats_rows)
    dump(folder/"source.json",provenance(__file__,stats.__file__,OUT/"dispatch/source.json",
                                        OUT/"states/NSW1_group.json",OUT/"states/QLD1_group.json",
                                        OUT/"states/TAS1_group.json"))
    print("complete",len(stats_rows))


if __name__=="__main__":
    main()
