import sys, pickle, glob; sys.path.insert(0, ".")
from common import *
try:
    from loguru import logger; logger.remove()
except Exception: pass
from sdm_robustness.io import load_master_table
a = None
b = pd.read_pickle(f"{W}/master_repaired.pkl"); m = load_master()
# the five WoCIDs: what the repaired table says they are
r = b.reset_index(drop=True); o = m.reset_index(drop=True)
print("\nfive records whose environment rows were out of sequence (repaired table):")
print(r[r.WoCID.isin(["WH7059", "WJ4037", "WJ4038", "WK9827", "WK9859"])][["WoCID", "Crayfish_scientific_name", "Status", "Accuracy", "Year_of_record", "lat_or", "long_or", "subc_id"]].to_string(index=False))
print("the same WoCIDs in the table as it is now:")
print(o[o.WoCID.isin(["WH7059", "WJ4037", "WJ4038", "WK9827", "WK9859"])][["WoCID", "Crayfish_scientific_name", "Status", "Accuracy", "Year_of_record", "lat_or", "long_or", "subc_id"]].to_string(index=False))
print("two ordinary examples (as it is now -> repaired):")
for w in ["WI5000", "WK2500"]:
    x = o[o.WoCID == w].iloc[0]; y = r[r.WoCID == w].iloc[0]; print(f"  {w}: {x.Crayfish_scientific_name} at {x.lat_or:.4f},{x.long_or:.4f} ({x.Accuracy}, {x.Year_of_record})  ->  {y.Crayfish_scientific_name} at {y.lat_or:.4f},{y.long_or:.4f} ({y.Accuracy}, {y.Year_of_record})")
# exposure of the four focal entities
SPD = {"Astacus astacus": ("Astacus astacus", None), "Austropotamobius torrentium (pooled)": ("Austropotamobius torrentium", None), "Faxonius limosus (alien)": ("Faxonius limosus", {"Alien", "Introduced"}), "Pacifastacus leniusculus (alien)": ("Pacifastacus leniusculus", {"Alien", "Introduced"})}
B = lambda x: np.asarray(pd.Series(x).fillna(False), dtype=bool)
chg = B(o.subc_id.to_numpy() != r.subc_id.to_numpy())
print("\nshare of an entity's records that carried another record's sub-catchment (original table):")
for e, (sp, st) in SPD.items():
    k = B(o.Crayfish_scientific_name == sp)
    if st: k = k & B(o.Status.isin(st))
    hi = k & B(o.Accuracy == "High") & B(o.distance_m <= 200); lo = k & ~B(o.Accuracy == "High")
    print(f"  {e:40s} records {k.sum():6d}: {chg[k].mean():.1%} | clean presences {hi.sum():5d}: {chg[hi].mean():.1%} | low-accuracy {lo.sum():5d}: {chg[lo].mean():.1%}")
print("  whole table by accuracy: High", f"{chg[B(o.Accuracy == 'High')].mean():.1%}", "| Low", f"{chg[~B(o.Accuracy == 'High')].mean():.1%}")
# Europe and basins on the repaired table
lat = r.groupby("subc_id").lat_or.median(); lon = r.groupby("subc_id").long_or.median()
ent_ids = {}
for e in ENT:
    d = pickle.load(open(f"{W}/rerun/rep/{e}/prep.pkl", "rb")); ids = d["acc"].subc_id.to_numpy(); basin = d["acc"].basin_id.to_numpy(); ent_ids[e] = (ids, basin)
    la, lo_ = lat.reindex(ids).to_numpy(), lon.reindex(ids).to_numpy(); eur = (lo_ > -12) & (lo_ < 45) & (la > 34) & (la < 72)
    bl, blo = lat.reindex(d["bench"].subc_id).to_numpy(), lon.reindex(d["bench"].subc_id).to_numpy(); beur = (blo > -12) & (blo < 45) & (bl > 34) & (bl < 72)
    out = pd.DataFrame({"lat": la[~eur].round(0), "lon": lo_[~eur].round(0)})
    reg = np.where(out.lon > 100, "East Asia", np.where(out.lon < -30, "North America", np.where(out.lon >= 45, "east of 45E", "other")))
    print(f"\n{e}: modelled {len(ids)}, outside the box (12W-45E, 34-72N): {(~eur).sum()} {pd.Series(reg).value_counts().to_dict()} | clean presences outside: {(~beur).sum()} of {len(beur)} | basins {len(np.unique(basin))}, basins with segments outside: {len(np.unique(basin[~eur]))}")
    any_high = B((r.Accuracy == "High").fillna(False).astype(bool).groupby(r.subc_id).any().reindex(ids)); print(f"   segments without any high-accuracy record: {(~any_high).mean():.1%}")
a_ids, a_b = ent_ids["Austropotamobius_torrentium_pooled"]; p_ids, p_b = ent_ids["Pacifastacus_leniusculus_alien"]
ta = pd.Series(a_b).value_counts(); tp = pd.Series(p_b).value_counts(); sh = pd.DataFrame({"torrentium": ta, "leniusculus": tp}).dropna(); sh["sum"] = sh.sum(axis=1)
print("\nbasins shared by A. torrentium and P. leniusculus, by combined number of modelled segments:"); print(sh.sort_values("sum", ascending=False).head(4).astype(int).to_string())
