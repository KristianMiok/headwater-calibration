import sys, os, pickle, glob, numpy as np, pandas as pd
from common import *
try:
    from loguru import logger; logger.remove()
except Exception: pass
ALPHA = 0.05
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
_m = {}
def master_for(kind):
    if kind in _m: return _m[kind]
    m = load_master(); fl = pd.read_pickle(f"{W}/flags_v2.pkl")
    if kind == "rep": m = repaired(m)
    elif kind == "corr2": m = m[~(fl.flag1 | fl.flag2).values]
    elif kind == "strict": m = m[~fl.batch.isin(["WH", "WI", "WJ", "WK"]).values]
    _m[kind] = m[["subc_id", "basin_id", "Accuracy", "Crayfish_scientific_name", "Status", "distance_m", "lat_or", "long_or"]].copy(); return _m[kind]
SP = {"Astacus_astacus": ("Astacus astacus", None), "Austropotamobius_torrentium_pooled": ("Austropotamobius torrentium", None),
      "Faxonius_limosus_alien": ("Faxonius limosus", {"Alien", "Introduced"}), "Pacifastacus_leniusculus_alien": ("Pacifastacus leniusculus", {"Alien", "Introduced"})}
def evaluate(kind, algo, level, europe_only=False):
    rows = []
    for e in ENT:
        base = f"{W}/rerun/{kind}/{e}"; reps = sorted(glob.glob(f"{base}/{algo}/L{level}/rep_*.npy"))
        if len(reps) < 30 or not os.path.exists(f"{base}/{algo}/bench.npy"): continue
        d = pickle.load(open(f"{base}/prep.pkl", "rb")); acc = d["acc"]; kept = d["kept"]
        hw = acc[kept].isna().sum(axis=1).to_numpy() >= 20; basin = acc.basin_id.to_numpy(); ids = acc.subc_id.to_numpy()
        b = np.load(f"{base}/{algo}/bench.npy"); r = np.stack([np.load(f) for f in reps])
        lo, hi = np.quantile(r, ALPHA / 2, axis=0), np.quantile(r, 1 - ALPHA / 2, axis=0); pre = (b >= lo) & (b <= hi); bias = r.mean(0) - b
        qs, qm = lobo(b, lo, hi, basin, hw); std = (b >= lo - qs) & (b <= hi + qs); mon = (b >= lo - qm) & (b <= hi + qm)
        m = master_for(kind); sp, st = SP[e]; own = m[m.Crayfish_scientific_name == sp]
        if st: own = own[own.Status.isin(st)]
        low_ids = set(own[own.Accuracy != "High"].subc_id); recs = m[m.subc_id.isin(set(ids))]
        any_high = (recs.Accuracy == "High").groupby(recs.subc_id).any().reindex(ids).fillna(False).to_numpy(bool)
        site = recs.groupby("subc_id").agg(lon=("long_or", "median"), lat=("lat_or", "median")).reindex(ids)
        eur = ((site.lon > -12) & (site.lon < 45) & (site.lat > 34) & (site.lat < 72)).to_numpy()
        own_low = np.isin(ids, list(low_ids)); cls = np.where(own_low, "A", np.where(~any_high, "B", "C"))
        sel = eur if europe_only else np.ones(len(ids), bool)
        for name, mask in [("all", sel), ("A", sel & (cls == "A")), ("B", sel & (cls == "B")), ("C", sel & (cls == "C")), ("notA", sel & (cls != "A"))]:
            row = dict(kind=kind, algo=algo, level=level, entity=e, cls=name, n=int(mask.sum()), pct_hw=100 * hw[mask].mean(), pct_outside_europe=100 * (~eur).mean(), n_total=len(ids), share=mask.sum() / sel.sum())
            for g, gm in (("hw", hw), ("non", ~hw)):
                k = mask & gm; row.update({f"pre_{g}": pre[k].mean(), f"lobo_{g}": std[k].mean(), f"mond_{g}": mon[k].mean(), f"bias_{g}": bias[k].mean(), f"width_{g}": np.median((hi - lo)[k])})
            row["gap"] = row["pre_non"] - row["pre_hw"]; rows.append(row)
    return pd.DataFrame(rows)
if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    kind, algo, level = sys.argv[1], sys.argv[2], int(sys.argv[3]); eo = len(sys.argv) > 4
    t = evaluate(kind, algo, level, europe_only=eo)
    if t.empty: print("no complete cells"); sys.exit()
    a = t[t.cls == "all"]
    print(f"=== {kind} {algo} L{level}{' (European segments only)' if eo else ''}: all modelled segments")
    print(a[["entity", "n", "pct_hw", "pct_outside_europe", "pre_hw", "pre_non", "gap", "lobo_hw", "lobo_non", "mond_hw", "mond_non", "bias_hw", "bias_non", "width_hw", "width_non"]].round(3).to_string(index=False))
    print("mean:", a[["pre_hw", "pre_non", "gap", "lobo_hw", "lobo_non", "mond_hw", "mond_non", "bias_hw", "bias_non"]].mean().round(3).to_dict(), "| total n", int(a.n.sum()))
    print("--- by record class (mean of entities)")
    print(t.groupby("cls")[["share", "pct_hw", "pre_hw", "pre_non", "gap", "mond_hw", "mond_non", "bias_hw", "bias_non"]].mean().round(3).to_string())
    print("--- class C gap by entity:", t[t.cls == "C"].set_index("entity").gap.round(3).to_dict())
    t.to_csv(f"{W}/eval_{kind}_{algo}_L{level}{'_eu' if eo else ''}.csv", index=False)
