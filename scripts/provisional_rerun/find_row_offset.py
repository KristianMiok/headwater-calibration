import numpy as np, pandas as pd
from common import *
m = load_master(); fl = pd.read_pickle(f"{W}/flags_v2.pkl")
def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180; a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))
d = m[["WoCID", "subc_id", "lat_or", "long_or", "lat_snap", "long_snap", "area_sqm"]].copy().reset_index(drop=True); d["batch"] = fl.batch.values
d["num"] = d.WoCID.str[2:].astype(int)
lo = d.index[(d.batch == "WH") & (d.num >= 6900)][0]; hi = d.index[d.batch == "WL"][0] + 300
inblock = np.zeros(len(d), bool); inblock[lo:hi] = True
# trusted location of each subc_id: median snapped coordinates of records outside the block, where they agree (spread < 2 km)
out = d[~inblock]; g = out.groupby("subc_id"); ref = g.agg(lat=("lat_snap", "median"), lon=("long_snap", "median"), n=("WoCID", "size"))
spread = hav(out.lat_snap, out.long_snap, g.lat_snap.transform("median"), g.long_snap.transform("median")).groupby(out.subc_id).max(); ref = ref[spread.reindex(ref.index) < 2]
print("trusted subc_ids:", len(ref))
lat, lon, sid = d.lat_snap.to_numpy(), d.long_snap.to_numpy(), d.subc_id.to_numpy()
idx = np.arange(lo, hi); has = np.isin(sid[idx], ref.index.values); idx = idx[has]; T = ref.loc[sid[idx]]
print("block rows:", hi - lo, "| with a trusted reference for the carried ID:", len(idx))
K = np.arange(-40, 41); D = np.full((len(idx), len(K)), np.inf)
for c, k in enumerate(K):
    j = idx + k; ok = (j >= 0) & (j < len(d)); D[ok, c] = hav(T.lat.values[ok], T.lon.values[ok], lat[j[ok]], lon[j[ok]])
best = K[D.argmin(axis=1)]; dmin = D.min(axis=1); d0 = D[:, K == 0][:, 0]
print("carried ID is at the record's own place (<1 km):", (d0 < 1).mean().round(3), "| some row within +-40 matches (<1 km):", (dmin < 1).mean().round(3))
hit = dmin < 1
print("best offset among matches:"); print(pd.Series(best[hit]).value_counts().sort_index().to_string())
# offset along the file
b = pd.DataFrame({"row": idx[hit], "k": best[hit]}); b["bin"] = (b.row - lo) // 2000
print(b.groupby("bin").k.agg(["size", "median", lambda x: x.mode().iloc[0], lambda x: (x == x.mode().iloc[0]).mean()]).round(2).to_string())
