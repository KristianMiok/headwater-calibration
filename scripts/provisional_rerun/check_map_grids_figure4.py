import os, pickle, numpy as np, pandas as pd
from pyproj import Transformer
W = os.path.expanduser("~/work")
m = pd.read_pickle(f"{W}/master_repaired.pkl")[["lat_or", "long_or", "long_snap", "Accuracy", "subc_id"]].copy()
m["low"] = m.Accuracy.astype(str).ne("High").to_numpy()
p = pickle.load(open(f"{W}/rerun/rep/Austropotamobius_torrentium_pooled/prep.pkl", "rb")); acc = p["acc"]
segs = set(acc.subc_id[acc.basin_id == 1173482]); on = m.subc_id.isin(segs).to_numpy(); east = m.long_snap.to_numpy(float) > 6.3
dist = pd.read_pickle(f"{W}/lattice_dist.pkl")["TK25 quadrant centre (DHDN)"]; grid = dist <= 30
E = m[on & east]; es = E.subc_id.unique()
anyhigh = (~E.low).groupby(E.subc_id).any()
print(f"eastern segments of the A. torrentium layer in basin 1173482: {len(es):,}; holding no high-accuracy record: {(~anyhigh).mean():.1%}")
L = on & east & m.low.to_numpy()
segs_grid = set(m.subc_id[L & grid]); print(f"eastern segments holding a low-accuracy record on a TK25 quadrant centre: {len(segs_grid):,} ({len(segs_grid)/len(es):.1%})")
u = m[L].drop_duplicates(["lat_or", "long_or"]); ug = m[L & grid].drop_duplicates(["lat_or", "long_or"])
print(f"distinct coordinates of eastern low-accuracy records: {len(u):,}; on quadrant centres: {len(ug):,} ({len(ug)/len(u):.1%}); records per distinct coordinate on centres {L[L].size and (L & grid).sum()/max(len(ug),1):.1f}, elsewhere {(L & ~grid).sum()/max(len(u)-len(ug),1):.1f}")
# where inside a TK25 quadrant cell (DHDN) do eastern low-accuracy records sit? 5 x 5 histogram of fractional positions
lonD, latD = Transformer.from_crs(4326, 4314, always_xy=True).transform(m.long_or.to_numpy(float)[L], m.lat_or.to_numpy(float)[L])
fx = np.mod(lonD, 5/60) / (5/60); fy = np.mod(latD, 3/60) / (3/60)
h, _, _ = np.histogram2d(fy, fx, bins=5, range=[[0, 1], [0, 1]])
print("position inside the quadrant cell, % of eastern low-accuracy records (rows = latitude, 5 x 5 bins; uniform = 4.0 each):"); print(np.round(100 * h / h.sum(), 1))
# same for high-accuracy records in the eastern layer, as control
H = on & east & ~m.low.to_numpy(); lonH, latH = Transformer.from_crs(4326, 4314, always_xy=True).transform(m.long_or.to_numpy(float)[H], m.lat_or.to_numpy(float)[H])
h2, _, _ = np.histogram2d(np.mod(latH, 3/60)/(3/60), np.mod(lonH, 5/60)/(5/60), bins=5, range=[[0, 1], [0, 1]]); print("control, eastern high-accuracy (n=%d): centre bin %.1f%%" % (H.sum(), 100 * h2[2, 2] / h2.sum()))
