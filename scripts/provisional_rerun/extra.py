import os, pickle, glob, numpy as np, pandas as pd
from common import *
from evalrun import master_for, SP, ALPHA
try:
    from loguru import logger; logger.remove()
except Exception: pass
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
kind = os.environ.get("KIND", "corr2"); rng = np.random.default_rng(20261127); m = master_for(kind)
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2)); a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
    return 2*6371*np.arcsin(np.sqrt(a))
boot_rows, dist_rows, comp_rows = [], [], []
for e in ENT:
    base = f"{W}/rerun/{kind}/{e}"; d = pickle.load(open(f"{base}/prep.pkl", "rb")); acc, kept = d["acc"], d["kept"]
    ids = acc.subc_id.to_numpy(); hw = acc[kept].isna().sum(axis=1).to_numpy() >= 20; basin = acc.basin_id.to_numpy()
    sp, st = SP[e]; own = m[m.Crayfish_scientific_name == sp]
    if st: own = own[own.Status.isin(st)]
    recs = m[m.subc_id.isin(set(ids))]; any_high = (recs.Accuracy == "High").groupby(recs.subc_id).any().reindex(ids).fillna(False).to_numpy(bool)
    own_low = np.isin(ids, list(set(own[own.Accuracy != "High"].subc_id))); cls = np.where(own_low, "A", np.where(~any_high, "B", "C"))
    site = recs.groupby("subc_id").agg(lon=("long_or", "median"), lat=("lat_or", "median")).reindex(ids); lat, lon = site.lat.to_numpy(), site.lon.to_numpy()
    # composition of the training sets
    hwb = d["bench"][kept].isna().sum(axis=1).to_numpy() >= 20; hwl = d["low"][kept].isna().sum(axis=1).to_numpy() >= 20
    comp_rows.append(dict(entity=e, n_clean=len(d["bench"]), hw_clean=hwb.mean(), n_low=len(d["low"]), hw_low=hwl.mean(), n_modelled=len(ids), hw_modelled=hw.mean(), n_basins=len(np.unique(basin)),
                          share_A=(cls == "A").mean(), share_B=(cls == "B").mean(), share_C=(cls == "C").mean(), n_pred=len(kept), n_upstream=sum(k.startswith("u_") for k in kept)))
    # distance from every modelled segment to the nearest segment of the entity's own low-accuracy pool
    A = np.where(cls == "A")[0]; dmin = np.full(len(ids), np.inf)
    for i in range(0, len(ids), 2000):
        dd = hav(lat[i:i+2000, None], lon[i:i+2000, None], lat[None, A], lon[None, A]); dmin[i:i+2000] = dd.min(axis=1)
    for algo in ("random_forest", "xgboost"):
        b = np.load(f"{base}/{algo}/bench.npy"); r = np.stack([np.load(f) for f in sorted(glob.glob(f"{base}/{algo}/L20/rep_*.npy"))])
        lo, hi = np.quantile(r, ALPHA/2, axis=0), np.quantile(r, 1-ALPHA/2, axis=0); cov = (b >= lo) & (b <= hi); bias = r.mean(0) - b
        # basin bootstrap of the headwater gap
        ub = np.unique(basin); idx = {x: np.where(basin == x)[0] for x in ub}
        def gap(sel, mask): 
            k = sel[mask[sel]]; h = hw[k]
            return np.nan if h.sum() < 5 or (~h).sum() < 5 else cov[k][~h].mean() - cov[k][h].mean()
        allidx = np.arange(len(ids)); obs = {c: gap(allidx, (cls == c) if c != "all" else np.ones(len(ids), bool)) for c in ("all", "A", "B", "C")}
        draws = {c: [] for c in obs}
        for _ in range(1000):
            sel = np.concatenate([idx[x] for x in rng.choice(ub, size=len(ub), replace=True)])
            for c in obs: draws[c].append(gap(sel, (cls == c) if c != "all" else np.ones(len(ids), bool)))
        for c in obs:
            q = np.nanpercentile(draws[c], [2.5, 97.5]); boot_rows.append(dict(entity=e, algo=algo, cls=c, gap=obs[c], lo=q[0], hi=q[1], n_basins=len(ub)))
        bins = [(-1, 1, "A itself or <1 km"), (1, 5, "1-5 km"), (5, 20, "5-20 km"), (20, 1e9, ">20 km")]
        for c in ("B", "C"):
            for a0, a1, lab in bins:
                k = (cls == c) & (dmin > a0) & (dmin <= a1)
                if k.sum() >= 30: dist_rows.append(dict(entity=e, algo=algo, cls=c, dist=lab, n=int(k.sum()), pct_hw=100*hw[k].mean(), cov=cov[k].mean(), bias=bias[k].mean()))
        if algo == "random_forest":
            for c in ("B", "C"): print(f"{e} class {c}: median distance to the nearest own low-accuracy segment {np.median(dmin[cls == c]):.1f} km; within 5 km {100*(dmin[cls == c] <= 5).mean():.0f}%")
comp = pd.DataFrame(comp_rows); boot = pd.DataFrame(boot_rows); dist = pd.DataFrame(dist_rows)
print("\n=== composition on the corrected table"); print(comp.round(3).to_string(index=False))
print("\n=== headwater gap with 95% basin-bootstrap interval (20% contamination)")
boot["txt"] = boot.apply(lambda r: f"{r.gap:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
print(boot.pivot(index=["algo", "entity"], columns="cls", values="txt")[["all", "C", "B", "A"]].to_string())
print("\n=== bias and coverage by distance to the entity's own low-accuracy pool (mean of entities)")
print(dist.groupby(["algo", "cls", "dist"], sort=False)[["n", "pct_hw", "cov", "bias"]].mean().round(3).to_string())
for name, t in (("composition", comp), ("gap_bootstrap", boot), ("distance_to_pool", dist)): t.to_csv(f"{W}/prov_{name}{'' if kind == 'corr2' else '_' + kind}.csv", index=False)
