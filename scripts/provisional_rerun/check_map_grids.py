import sys, pickle, os; sys.path.insert(0, ".")
import numpy as np, pandas as pd
from pyproj import Transformer
W = os.path.expanduser("~/work")
m = pd.read_pickle(f"{W}/master_repaired.pkl")[["WoCID", "lat_or", "long_or", "long_snap", "Accuracy", "Crayfish_scientific_name", "Year_of_record", "subc_id", "basin_id"]].copy()
m["low"] = m.Accuracy.astype(str).ne("High").to_numpy()
p = pickle.load(open(f"{W}/rerun/rep/Austropotamobius_torrentium_pooled/prep.pkl", "rb")); acc = p["acc"]
segs = set(acc.subc_id[acc.basin_id == 1173482]); on_seg = m.subc_id.isin(segs).to_numpy(); east = m.long_snap.to_numpy(float) > 6.3
lat0, lon0 = m.lat_or.to_numpy(float), m.long_or.to_numpy(float)
de = (lon0 > 5.87) & (lon0 < 15.04) & (lat0 > 47.27) & (lat0 < 55.06)
S = {"east low": on_seg & east & m.low.to_numpy(), "Germany box low": de & m.low.to_numpy(), "Germany box high": de & ~m.low.to_numpy()}
ok = np.isfinite(lat0) & np.isfinite(lon0)
def dproj(x, y, pitch, phase):
    fx = np.mod(x - phase, pitch); fy = np.mod(y - phase, pitch); return np.hypot(np.minimum(fx, pitch - fx), np.minimum(fy, pitch - fy))
def dgeo(lon, lat, plon, plat, olon, olat):
    fx = np.mod(lon - olon, plon); fy = np.mod(lat - olat, plat)
    return np.hypot(np.minimum(fx, plon - fx) * 111.32e3 * np.cos(np.radians(lat)), np.minimum(fy, plat - fy) * 110.57e3)
tr = lambda a, b: Transformer.from_crs(a, b, always_xy=True).transform(lon0, lat0)
lonD, latD = tr(4326, 4314)                      # DHDN geographic (Potsdam datum), the datum of the TK25 sheet grid
E32, N32 = tr(4326, 25832); E33, N33 = tr(4326, 25833); e32, n32 = tr(4326, 23032); e33, n33 = tr(4326, 23033)
X, Y = tr(4326, 3035); G3x, G3y = tr(4326, 31467)
z33 = lon0 >= 12
tests = {
 "TK25 quadrant centre (DHDN)": dgeo(lonD, latD, 5/60, 3/60, 2.5/60, 1.5/60),
 "TK25 quarter-quadrant centre (DHDN)": dgeo(lonD, latD, 2.5/60, 1.5/60, 1.25/60, 0.75/60),
 "TK25 sheet centre (DHDN)": dgeo(lonD, latD, 10/60, 6/60, 5/60, 3/60),
 "TK25 quadrant centre (WGS84)": dgeo(lon0, lat0, 5/60, 3/60, 2.5/60, 1.5/60),
 "UTM 10 km centre, ETRS89, own zone": np.where(z33, dproj(E33, N33, 1e4, 5e3), dproj(E32, N32, 1e4, 5e3)),
 "UTM 10 km centre, ETRS89, zone 32 throughout": dproj(E32, N32, 1e4, 5e3),
 "UTM 10 km centre, ED50, own zone": np.where(z33, dproj(e33, n33, 1e4, 5e3), dproj(e32, n32, 1e4, 5e3)),
 "UTM 10 km corner, ED50, own zone": np.where(z33, dproj(e33, n33, 1e4, 0), dproj(e32, n32, 1e4, 0)),
 "LAEA 10 km centre": dproj(X, Y, 1e4, 5e3),
 "Gauss-Krueger zone 3, 10 km centre": dproj(G3x, G3y, 1e4, 5e3),
 "Gauss-Krueger zone 3, 1 km centre": dproj(G3x, G3y, 1e3, 5e2),
 "0.1 degree grid point": dgeo(lon0, lat0, 0.1, 0.1, 0, 0),
 "0.1 degree cell centre": dgeo(lon0, lat0, 0.1, 0.1, 0.05, 0.05),
 "whole arc-minute": dgeo(lon0, lat0, 1/60, 1/60, 0, 0),
}
pd.set_option("display.width", 250)
rows = []
for k, v in tests.items():
    r = {"grid": k}
    for sn, s in S.items():
        s = s & ok; r[f"{sn} <=30 m"] = round(100 * (v[s] <= 30).mean(), 1); r[f"{sn} <=150 m"] = round(100 * (v[s] <= 150).mean(), 1)
    rows.append(r)
print({k: int((v & ok).sum()) for k, v in S.items()})
print(pd.DataFrame(rows).to_string(index=False))
q = tests["TK25 quadrant centre (DHDN)"]; L = S["east low"] & ok
print("\neast low on TK25 quadrant centres (DHDN, <=30 m):", int((q[L] <= 30).sum()), "of", int(L.sum()), "| segments holding one:", m.subc_id[L & (q <= 30)].nunique(), "of", m.subc_id[on_seg & east].nunique(), "eastern segments")
print("species:", m.Crayfish_scientific_name[L & (q <= 30)].value_counts().head(6).to_dict(), "| years:", m.Year_of_record[L & (q <= 30)].quantile([.1, .5, .9]).to_dict())
pd.to_pickle({k: v for k, v in tests.items()}, f"{W}/lattice_dist.pkl")
