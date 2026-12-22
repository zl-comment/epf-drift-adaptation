"""Estimate paired contrasts with joint block draws across regions, seeds and rules."""
from pathlib import Path
import sys
import numpy as np

from .panels import ca, OUT, GRIDS, METRICS, CASH, NAMES, record


def combine(mode):
    folder=OUT/mode
    dest=OUT/"results"/mode
    record(dest)
    seeds=ca.SEEDS[:1] if mode=="fitted" else ca.SEEDS
    paths=[folder/f"{r}_{s}.npz" for r in ca.REGIONS for s in seeds]
    panels={}
    for i,p in enumerate(paths):
        with np.load(p) as z:
            if i and set(z.files)!=set(panels):
                raise ValueError("Mismatched panel keys")
            for k in z.files:
                panels.setdefault(k,[]).append(z[k])
    ca.write_json(dest/"panels.json",{p.name:ca.digest(p) for p in paths})
    data={k:np.stack(v).reshape(3,len(seeds),*v[0].shape).mean(1) for k,v in panels.items()}
    if mode=="frozen":
        ca.write_json(dest/"groups.json",dict(zip(ca.REGIONS,data.pop("check").astype(int).tolist())))
        lead=[]
        for key in list(data):
            if key.endswith("__lead"):
                for h,values in enumerate(data.pop(key).mean(0)):
                    lead.append(dict(model=key.split("__")[0],lead=h+1,**dict(zip(METRICS,values))))
        ca.write_csv(dest/"lead.csv",lead)
    names=[*METRICS,"gap80","gap90"]
    def metrics(key):
        return CASH if mode=="economics" or key.endswith("__cash") else names

    def summary(key,v,weights,starts):
        if metrics(key)==CASH:
            v=np.concatenate([np.ones((*v.shape[:2],1)),v],axis=2)
        totals=np.add.reduceat(v,starts,axis=1)
        sample=weights@totals
        # A ratio is formed within each region before the macro average.
        if (sample[:,:,0]==0).any():
            raise ValueError("Bootstrap replicate without a regional denominator")
        mean=(sample[:,:,1:]/sample[:,:,:1]).mean(0)
        if metrics(key)!=CASH:
            mean=np.column_stack([mean,abs(mean[:,6]-mean[:,7]),abs(mean[:,9]-mean[:,10])])
        return mean

    def pairs():
        if mode=="economics":
            for grid in GRIDS:
                for a in NAMES:
                    for b in ("tree","raw","aemo","adjusted"):
                        yield grid+"__"+a,grid+"__"+b
            for a in [*NAMES,"raw","tree","adjusted"]:
                yield "base__"+a,"base__"+a+"_median"
                yield "base__"+a+"_median","base__aemo"
            return
        for name in NAMES:
            if mode=="frozen":
                for k in ("all","prior","actual"):
                    yield name+"__"+k,"tree__"+k
                for k in ("all","actual"):
                    for other in ("raw","sym","first","loc","0","25","65","75","85"):
                        yield name+"_50__"+k,name+"_"+other+"__"+k
                    yield name+"_50__"+k,"cold__"+k
                    yield name+"_loc__"+k,name+"_raw__"+k
            else:
                for k in ("all","actual","cash"):
                    for tree in ("roll","fixed"):
                        for arm in ("global","both"):
                            yield f"{name}_{arm}_{tree}__{k}",f"{tree}__{k}"
                    for arm in ("global","both"):
                        yield f"{name}_{arm}_roll__{k}",f"{name}_{arm}_fixed__{k}"
                    for kind in ("roll","net","fixed"):
                        for a,b in [("both","global"),("plain","global"),("anchor","plain"),
                                    ("compress","plain"),("both","compress"),("both","anchor")]:
                            if kind!="fixed" or a=="both" and b=="global":
                                yield f"{name}_{a}_{kind}__{k}",f"{name}_{b}_{kind}__{k}"

    values={}
    contrasts=[]
    for days in ca.BLOCKS:
        starts,w,_=ca.resample(731,days)
        w=np.vstack([np.ones(len(starts)),w])
        dist={k:summary(k,v,w,starts) for k,v in data.items()}
        for k,v in dist.items():
            if days==7:
                values[k]=dict(zip(metrics(k),v[0]))
            else:
                np.testing.assert_allclose(v[0],list(values[k].values()),rtol=0,atol=1e-8)
        def add(a,b,diff):
            for m,x in zip(metrics(a),diff.T):
                contrasts.append(dict(days=days,model=a,reference=b,metric=m,
                                      **ca.interval(x[0],x[1:])))
        for a,b in pairs():
            add(a,b,dist[a]-dist[b])
        if mode=="fitted":
            for name in NAMES:
                for k in ("all","actual","cash"):
                    a,b=[name+"_both_"+t+"__"+k for t in ("roll","fixed")]
                    c,d=[name+"_global_"+t+"__"+k for t in ("roll","fixed")]
                    add(a,"interaction",dist[a]-dist[b]-dist[c]+dist[d])
    ca.write_json(dest/"values.json",values)
    ca.write_csv(dest/"paired.csv",contrasts)
    print(mode,len(values),len(contrasts),"ok",flush=True)


if __name__=="__main__":
    for mode in sys.argv[1:]:
        combine(mode)
