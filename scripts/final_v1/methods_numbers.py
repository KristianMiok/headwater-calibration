#!/usr/bin/env python3
"""Paper 9: numbers quoted in Methods 2.1-2.5 and in the Figure 4 legend, from data/raw and the map layers.
Writes results/tables/methods_numbers.csv and prints them."""
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; RAW = ROOT / "data" / "raw"; T = ROOT / "results" / "tables"
FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled", "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]
rows = []
for e in FOCAL:
    X = pd.read_parquet(RAW / e / "predictors.parquet"); f = [c for c in X.columns if c not in ("subc_id", "basin_id")]
    M = X[f].isna().to_numpy(); up = np.array([c.startswith("u_") for c in f]); loc = ~up
    nmiss = M.sum(1); hw = nmiss >= 20
    full_up = M[:, up].all(1); any_up = M[:, up].any(1)
    hw_up_block = hw & full_up; hw_local_block = hw & ~any_up
    rows.append(dict(entity=e, n=len(X), n_basins=X.basin_id.nunique(), n_pred=len(f), n_up=int(up.sum()), n_local=int(loc.sum()),
                     pct_no_missing=100 * (nmiss == 0).mean(), pct_headwater=100 * hw.mean(), pct_between=100 * ((nmiss > 0) & (nmiss < 20)).mean(),
                     pct_hw_full_upstream_block=100 * hw_up_block.sum() / hw.sum(), pct_hw_local_block_only=100 * hw_local_block.sum() / hw.sum(),
                     local_block_min=int(M[hw_local_block][:, loc].sum(1).min()) if hw_local_block.any() else np.nan,
                     local_block_max=int(M[hw_local_block][:, loc].sum(1).max()) if hw_local_block.any() else np.nan,
                     pct_hw_other=100 * (hw & ~hw_up_block & ~hw_local_block).sum() / hw.sum()))
t = pd.DataFrame(rows); pd.set_option("display.width", 250); print(t.round(2).to_string(index=False))
print(f"total modelled segments {t.n.sum():,}; basins per entity {t.n_basins.min()}-{t.n_basins.max()}")
t.to_csv(T / "methods_numbers.csv", index=False)
# Figure 4 legend: coverage in basin 1173482 at 20%, random forest
out = []
for e in ("Austropotamobius_torrentium_pooled", "Pacifastacus_leniusculus_alien"):
    L = pd.read_csv(T / f"map_layer_{e}_random_forest_L20.csv"); L = L[L.basin == 1173482]
    for g, m in (("headwater", L.headwater == 1), ("non-headwater", L.headwater == 0)):
        out.append(dict(entity=e, group=g, n=int(m.sum()), before=L.covered_before[m].mean(), standard=L.covered_stdLOBO[m].mean(), mondrian=L.covered_mondrian[m].mean()))
f4 = pd.DataFrame(out); print("\nFigure 4 basin 1173482"); print(f4.round(3).to_string(index=False)); f4.to_csv(T / "figure4_basin_coverage.csv", index=False)

# Figure S2 legend: sign of the miscalibration distance across the modelled extent (random forest, 20%)
s2 = []
for e in ("Austropotamobius_torrentium_pooled", "Pacifastacus_leniusculus_alien"):
    L = pd.read_csv(T / f"map_layer_{e}_random_forest_L20.csv"); neg = int((L.miscal_distance < 0).sum()); pos = int((L.miscal_distance > 0).sum())
    s2.append(dict(entity=e, n=len(L), negative=neg, positive=pos, share_negative=neg / (neg + pos)))
s2 = pd.DataFrame(s2); print("\nFigure S2"); print(s2.round(3).to_string(index=False)); s2.to_csv(T / "figureS2_counts.csv", index=False)

# Limitations: share of modelled segments that hold no high-accuracy record (table the models were fitted on)
tab = ROOT / "data" / "interim" / "pleniusculus_europe_v1" / "table_v1_pleniusculus_europe.csv"
rec = pd.read_csv(tab, usecols=["subc_id", "Accuracy"], low_memory=False); hi = rec.assign(h=rec.Accuracy.eq("High")).groupby("subc_id").h.any()
nh = []
for e in FOCAL:
    ids = pd.read_parquet(RAW / e / "predictors.parquet", columns=["subc_id"]).subc_id
    nh.append(dict(entity=e, pct_no_high=100 * (~hi.reindex(ids).fillna(False).astype(bool)).mean()))
nh = pd.DataFrame(nh); print("\nModelled segments without any high-accuracy record (%)"); print(nh.round(1).to_string(index=False)); nh.to_csv(T / "no_high_share.csv", index=False)

# Figure 4 legend and Discussion: eastern part of the basin (east of 6.3 E), map-grid records (needs pyproj)
try:
    from pyproj import Transformer
    rec = pd.read_csv(tab, usecols=["subc_id", "Accuracy", "lat_or", "long_or", "long_snap"], low_memory=False)
    lonD, latD = Transformer.from_crs(4326, 4314, always_xy=True).transform(rec.long_or.to_numpy(float), rec.lat_or.to_numpy(float))   # DHDN, datum of the TK25 sheets
    fx = np.mod(lonD - 2.5 / 60, 5 / 60); fy = np.mod(latD - 1.5 / 60, 3 / 60)
    d = np.hypot(np.minimum(fx, 5 / 60 - fx) * 111.32e3 * np.cos(np.radians(latD)), np.minimum(fy, 3 / 60 - fy) * 110.57e3)
    rec["tk25"] = d <= 30; rec["low"] = rec.Accuracy.ne("High")
    out = []
    for e in ("Austropotamobius_torrentium_pooled", "Pacifastacus_leniusculus_alien"):
        X = pd.read_parquet(RAW / e / "predictors.parquet", columns=["subc_id", "basin_id"]); segs = set(X.subc_id[X.basin_id == 1173482])
        r = rec[rec.subc_id.isin(segs)]; east = r[r.long_snap > 6.3]; es = east.subc_id.unique()
        out.append(dict(entity=e, east_segments=len(es), pct_east_low_only=100 * (~east.groupby("subc_id").low.apply(lambda x: (~x).any())).mean(),
                        pct_east_with_tk25_record=100 * east[east.low & east.tk25].subc_id.nunique() / len(es),
                        pct_east_low_records_on_tk25=100 * east[east.low].tk25.mean()))
    lat = (rec.lat_or > 47.27) & (rec.lat_or < 55.06) & (rec.long_or > 5.87) & (rec.long_or < 15.04)
    out.append(dict(entity="Germany box, all low-accuracy records", pct_east_low_records_on_tk25=100 * rec[lat & rec.low].tk25.mean()))
    out.append(dict(entity="Germany box, all high-accuracy records", pct_east_low_records_on_tk25=100 * rec[lat & ~rec.low].tk25.mean()))
    g = pd.DataFrame(out); print("\nMap-grid records (TK25 quadrant centres, within 30 m)"); print(g.round(1).to_string(index=False)); g.to_csv(T / "tk25_grid_shares.csv", index=False)
except ImportError:
    print("pyproj not installed: map-grid shares skipped")
