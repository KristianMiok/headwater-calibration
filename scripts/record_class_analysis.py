"""Coverage of the modelled segments by the kind of occurrence record they hold.

Run from the repository root:

    python scripts/record_class_analysis.py --master /path/to/combined_data_true_master.csv

Needs numpy, pandas, pyarrow. The master occurrence table is not part of this
repository; it is the table the modelling pipeline read (World of Crayfish records
joined to the segment predictors).

What it does
------------
1. Rebuilds, for each focal entity, the three record sets of the modelling pipeline:
   clean presences (High accuracy, snapped <= 200 m), the entity's own low-accuracy
   pool (accuracy not High) and the accessible area (every segment that holds at
   least one crayfish record of any species and either accuracy class, in a basin
   with a clean presence, minus the clean-presence segments). Checks that the
   accessible area equals the stored modelled segments.
2. Assigns each modelled segment to a record class:
     A  in the entity's own low-accuracy pool (can enter training as a presence),
     B  holds only low-accuracy records, of other species,
     C  holds at least one High-accuracy record.
3. Reports the share of headwater segments in each record set and the coverage of
   the clean-data benchmark by the contaminated ensemble, before calibration and
   after standard and Mondrian leave-one-basin-out conformal calibration, by record
   class and headwater status.

Writes results/tables/record_class_composition.csv and record_class_coverage.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--master", required=True)
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
args = ap.parse_args()
ROOT = Path(args.root); RAW = ROOT / "data" / "raw"; TAB = ROOT / "results" / "tables"
ALPHA, MIN_MISSING = 0.05, 20
ENT = {"Astacus_astacus": ("Astacus astacus", None),
       "Austropotamobius_torrentium_pooled": ("Austropotamobius torrentium", None),
       "Faxonius_limosus_alien": ("Faxonius limosus", {"Alien", "Introduced"}),
       "Pacifastacus_leniusculus_alien": ("Pacifastacus leniusculus", {"Alien", "Introduced"})}
META = ["WoCID", "Accuracy", "Crayfish_scientific_name", "Status", "basin_id", "subc_id", "strahler", "distance_m"]

X = {e: pd.read_parquet(RAW / e / "predictors.parquet").sort_values("subc_id").reset_index(drop=True) for e in ENT}
kept = {e: [c for c in X[e].columns if c not in ("subc_id", "basin_id")] for e in ENT}
parts = []
for ch in pd.read_csv(args.master, chunksize=15000, low_memory=False):
    m = ch[META].copy()
    pc = [c for c in ch.columns if c.startswith(("l_", "u_"))]
    m["any_pred"] = ch[pc].notna().any(axis=1).values
    for e in ENT:
        m[f"hw_{e}"] = ch[kept[e]].isna().sum(axis=1).values >= MIN_MISSING
    parts.append(m)
master = pd.concat(parts, ignore_index=True)
master["high"] = master.Accuracy.astype(str).isin({"high", "High", "HIGH"})
dedup = lambda d: d.sort_values("subc_id").drop_duplicates(subset=["subc_id"])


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


comp, cov = [], []
for e, (sp, status) in ENT.items():
    base = master[master.Crayfish_scientific_name == sp]
    if status: base = base[base.Status.isin(status)]
    clean = dedup(base[base.high & (base.distance_m <= 200)]); low = dedup(base[~base.high])
    acc = master[master.basin_id.astype(str).isin(set(clean.basin_id.astype(str))) & ~master.subc_id.isin(set(clean.subc_id))]
    rebuilt = dedup(acc); rebuilt = rebuilt[rebuilt.any_pred]
    ids = X[e].subc_id.values
    assert set(rebuilt.subc_id) == set(ids), f"{e}: rebuilt accessible area differs from the stored modelled segments"
    hw = X[e][kept[e]].isna().sum(axis=1).values >= MIN_MISSING
    basin = X[e].basin_id.values
    any_high = acc.groupby("subc_id").high.any().reindex(ids).values.astype(bool)
    own_low = np.isin(ids, low.subc_id.values)
    cls = np.where(own_low, "A own low-accuracy pool", np.where(~any_high, "B low-accuracy only, other species", "C holds a High-accuracy record"))
    comp.append(dict(entity=e, n_clean=len(clean), hw_share_clean=clean[f"hw_{e}"].mean(), n_low_pool=len(low), hw_share_low_pool=low[f"hw_{e}"].mean(),
                     n_modelled=len(ids), hw_share_modelled=hw.mean(), share_A=(cls == cls[own_low][0]).mean() if own_low.any() else 0.0,
                     share_B=(cls == "B low-accuracy only, other species").mean(), share_C=(cls == "C holds a High-accuracy record").mean(),
                     median_snap_m_clean=clean.distance_m.median(), median_snap_m_low_pool=low.distance_m.median()))
    for algo in ("random_forest", "xgboost"):
        b = np.load(RAW / e / f"benchmark_{algo}_combined.npy").astype(float)
        for level in (3, 10, 20):
            r = np.load(RAW / e / f"replicates_{algo}_combined_L{level}.npy").astype(float)
            lo, hi = np.quantile(r, ALPHA / 2, axis=0), np.quantile(r, 1 - ALPHA / 2, axis=0)
            pre = (b >= lo) & (b <= hi); bias = r.mean(0) - b
            qs, qm = lobo(b, lo, hi, basin, hw)
            std = (b >= lo - qs) & (b <= hi + qs); mon = (b >= lo - qm) & (b <= hi + qm)
            for name, mask in [(c, cls == c) for c in sorted(set(cls))] + [("all segments", np.ones(len(ids), bool)), ("all except class A", ~own_low)]:
                for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                    k = mask & g
                    cov.append(dict(entity=e, algorithm=algo, level=level, record_class=name, group=grp, n=int(k.sum()),
                                    cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean()))
comp = pd.DataFrame(comp); cov = pd.DataFrame(cov)
comp.to_csv(TAB / "record_class_composition.csv", index=False); cov.to_csv(TAB / "record_class_coverage.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
print("Headwater share by record set"); print(comp.round(3).to_string(index=False))
w = cov.pivot_table(index=["algorithm", "level", "record_class"], columns="group", values=["cov_pre", "cov_lobo", "cov_mond", "bias"], aggfunc="mean")
w[("gap", "pre")] = w[("cov_pre", "non_hw")] - w[("cov_pre", "headwater")]
print("\nMean of the four entities"); print(w.round(3).to_string())
g = cov.pivot_table(index=["algorithm", "level", "entity"], columns=["record_class", "group"], values="cov_pre")
gap = pd.DataFrame({c: g[(c, "non_hw")] - g[(c, "headwater")] for c in sorted(cov.record_class.unique())})
print("\nHeadwater gap (non-headwater minus headwater coverage, before calibration) by entity, 20% contamination"); print(gap.xs(20, level="level").round(3).to_string())
