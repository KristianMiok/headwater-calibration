"""Add reg_id (Hydrography90m regional-unit / download-tile ID) to the two
map-layer CSVs. reg_id lives in the sdm-robustness master network table,
keyed by subc_id, and was not carried into predictors.parquet.
Run from headwater-calibration root:  uv run python scripts/add_reg_id.py
"""
import sys
import pandas as pd
from pathlib import Path

# the repaired occurrence table v1 (reg_id is a property of the sub-catchment, so any table with the right subc_id works)
MASTER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / "Desktop/Papers/master_table_repaired_v1/combined_data_true_master_repaired_v1.csv"
MAPS = [
    "results/tables/map_layer_Austropotamobius_torrentium_pooled_random_forest_L20.csv",
    "results/tables/map_layer_Pacifastacus_leniusculus_alien_random_forest_L20.csv",
]

# detect the right column names in the master (don't assume)
cols = list(pd.read_csv(MASTER, nrows=0).columns)

def pick(cands):
    low = {c.lower(): c for c in cols}
    for c in cands:
        if c in cols:
            return c
        if c.lower() in low:
            return low[c.lower()]
    return None

subc_col = pick(["subc_id", "subcatchment_id", "subc"])
reg_col = pick(["reg_id", "reg_unit", "regional_unit", "reg"])
print(f"master has {len(cols)} columns; using subc={subc_col!r}, reg={reg_col!r}")
if subc_col is None or reg_col is None:
    print("!! could not locate subc_id / reg_id. Master columns:")
    print(cols)
    raise SystemExit(1)

m = pd.read_csv(MASTER, usecols=[subc_col, reg_col])
lut = (m.dropna(subset=[subc_col])
         .drop_duplicates(subc_col)
         .set_index(subc_col)[reg_col])
print(f"subc_id -> reg_id lookup: {len(lut):,} segments, {lut.nunique()} distinct reg_id values")

for path in MAPS:
    df = pd.read_csv(path)
    df["reg_id"] = df["subc_id"].map(lut)
    miss = int(df["reg_id"].isna().sum())
    df.to_csv(path, index=False)
    units = sorted(int(x) for x in df["reg_id"].dropna().unique())
    print(f"\n{Path(path).name}")
    print(f"  rows {len(df)}, reg_id missing {miss}  (should be 0)")
    print(f"  regional units (download tiles) in this layer: {units}  (should be a small set)")
