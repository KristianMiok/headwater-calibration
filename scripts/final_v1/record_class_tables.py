#!/usr/bin/env python3
"""Paper 9, Tables S6-S8 from data/raw only (surfaces, predictors and segment_record_class.csv).

S6  coverage before and after calibration and bias, by record class x network position x ensemble x level;
S7  difference in coverage between non-headwater and headwater segments at 20%, with a 95% interval from
    1,000 resamples of river basins (seed 20261127; resamples with fewer than 5 segments in a group skipped);
S8  bias and coverage of classes B and C by distance to the entity's own low-accuracy records (20%).
Headwater = at least 20 missing predictors. Calibration as in reproduce_tables.py (leave-one-basin-out,
standard and Mondrian).
Writes results/tables/record_class_coverage.csv, record_class_gap_bootstrap.csv, record_class_distance_to_pool.csv.
"""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; RAW = ROOT / "data" / "raw"; TAB = ROOT / "results" / "tables"
ALPHA, MIN_MISSING, B, SEED = 0.05, 20, 1000, 20261127
FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled", "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]
BINS = [(-1, 1, "less than 1 km"), (1, 5, "1 to 5 km"), (5, 20, "5 to 20 km"), (20, 1e9, "more than 20 km")]
LABEL = {"A": "A own low-accuracy pool", "B": "B low-accuracy only, other species", "C": "C holds a High-accuracy record"}
def cq(s):
    n = len(s); return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher"))
def lobo(b, lo, hi, basin, hw):
    sc = np.clip(np.maximum(lo - b, b - hi), 0, None); qs = np.full(len(b), np.nan); qm = np.full(len(b), np.nan)
    for bid in np.unique(basin):
        te = basin == bid; ca = ~te
        if ca.sum() < 20: continue
        q = cq(sc[ca]); qs[te] = q
        for g in (True, False):
            cg, tg = ca & (hw == g), te & (hw == g)
            if tg.sum(): qm[tg] = q if cg.sum() < 10 else cq(sc[cg])
    return qs, qm
rng = np.random.default_rng(SEED); cov, boot, dist = [], [], []
for e in FOCAL:
    X = pd.read_parquet(RAW / e / "predictors.parquet"); ids = X.subc_id.to_numpy(); basin = X.basin_id.to_numpy()
    hw = X.drop(columns=["subc_id", "basin_id"]).isna().sum(axis=1).to_numpy() >= MIN_MISSING
    rc = pd.read_csv(RAW / e / "segment_record_class.csv").set_index("subc_id").reindex(ids)
    cls = rc.record_class.to_numpy(); dmin = rc.km_to_own_low_accuracy.to_numpy()
    ub = np.unique(basin); members = {u: np.flatnonzero(basin == u) for u in ub}
    draws = [np.concatenate([members[u] for u in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(B)]
    for algo in ("random_forest", "xgboost"):
        b = np.load(RAW / e / f"benchmark_{algo}_combined.npy")
        for level in (3, 10, 20):
            r = np.load(RAW / e / f"replicates_{algo}_combined_L{level}.npy")
            lo, hi = np.quantile(r, ALPHA / 2, axis=0), np.quantile(r, 1 - ALPHA / 2, axis=0); pre = (b >= lo) & (b <= hi); bias = r.mean(0) - b
            qs, qm = lobo(b, lo, hi, basin, hw); std = (b >= lo - qs) & (b <= hi + qs); mon = (b >= lo - qm) & (b <= hi + qm)
            for name, mask in [(LABEL[c], cls == c) for c in "ABC"] + [("all segments", np.ones(len(ids), bool)), ("all except class A", cls != "A")]:
                for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                    k = mask & g
                    cov.append(dict(entity=e, algorithm=algo, level=level, record_class=name, group=grp, n=int(k.sum()), cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean()))
            if level != 20: continue
            def gap(sel, mask):
                k = sel[mask[sel]]; h = hw[k]
                return np.nan if h.sum() < 5 or (~h).sum() < 5 else pre[k][~h].mean() - pre[k][h].mean()
            for c in ("all", "A", "B", "C"):
                mask = np.ones(len(ids), bool) if c == "all" else cls == c
                vals = np.array([gap(s, mask) for s in draws]); q = np.nanpercentile(vals, [2.5, 97.5])
                boot.append(dict(entity=e, algorithm=algo, level=level, record_class=c, share=mask.mean(), gap=gap(np.arange(len(ids)), mask), lo=q[0], hi=q[1], includes_zero=bool(q[0] <= 0 <= q[1]), n_basins=len(ub), n_valid_draws=int(np.isfinite(vals).sum())))
            for c in ("B", "C"):
                for d0, d1, lab in BINS:
                    k = (cls == c) & (dmin > d0) & (dmin <= d1)
                    dist.append(dict(entity=e, algorithm=algo, record_class=c, distance=lab, n=int(k.sum()), pct_headwater=100 * hw[k].mean() if k.any() else np.nan,
                                     coverage=pre[k].mean() if k.any() else np.nan, bias=bias[k].mean() if k.any() else np.nan, median_distance_km_class=float(np.median(dmin[cls == c]))))
pd.DataFrame(cov).to_csv(TAB / "record_class_coverage.csv", index=False); boot = pd.DataFrame(boot); boot.to_csv(TAB / "record_class_gap_bootstrap.csv", index=False); pd.DataFrame(dist).to_csv(TAB / "record_class_distance_to_pool.csv", index=False)
pd.set_option("display.width", 220)
boot["txt"] = boot.apply(lambda r: f"{r.gap:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
print(boot.pivot(index=["algorithm", "entity"], columns="record_class", values="txt")[["all", "C", "B", "A"]].to_string())
print("intervals including zero:", boot.groupby(["algorithm", "record_class"]).includes_zero.sum().to_dict())
