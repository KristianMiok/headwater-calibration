#!/usr/bin/env python3
"""Paper 9 (E&E version): the headwater analysis repeated on models fitted with LOCAL predictors only.

The local-only models (track local_only; scripts/final_v1/local_only_sensitivity.sh for random forest and
XGBoost, the EDS rerun for the consensus) never see an upstream-aggregated predictor, so no upstream value
is imputed for headwater segments. Headwater status, basins and record classes are those of the main
analysis (combined predictor matrix in data/raw/<entity>/predictors.parquet: at least 20 missing
predictors; segment_record_class.csv). Coverage, bias, width and leave-one-basin-out calibration (standard
and Mondrian) exactly as in reproduce_tables.py and record_class_tables.py; the combined-track values are
recomputed here with the same code for a like-for-like comparison. Basin-bootstrap intervals use the same
seed and the same resamples as record_class_tables.py (Table S7).

Inputs: data/raw (combined surfaces, predictors, record classes), data/interim/sens_local_only_v1
(random forest, XGBoost), data/interim/sens_local_only_pb (consensus, local only) and
results/tables/protocol_b_headwater.csv (consensus, combined).
Writes data/interim/sens_local_only_v1/analysis/*.csv and prints the summary.
Usage: python scripts/final_v1/local_only_analysis.py [--entities ...]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, SENS, PB = ROOT / "data" / "raw", ROOT / "data" / "interim" / "sens_local_only_v1", ROOT / "data" / "interim" / "sens_local_only_pb"
OUT = SENS / "analysis"; OUT.mkdir(parents=True, exist_ok=True)
ALPHA, MIN_MISSING, B, SEED = 0.05, 20, 1000, 20261127
FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled", "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]
ALGOS, LEVELS = ("random_forest", "xgboost"), (3, 10, 20)
ap = argparse.ArgumentParser(); ap.add_argument("--entities", nargs="*", default=FOCAL); a = ap.parse_args()

def cq(s):
    n = len(s); return float(np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - ALPHA)) / n), method="higher"))

def lobo(b, lo, hi, basin, hw):
    sc = np.clip(np.maximum(lo - b, b - hi), 0, None); qs = np.full(len(b), np.nan); qm = np.full(len(b), np.nan)
    for bid in np.unique(basin):
        te = basin == bid; ca = ~te
        if ca.sum() < 20 or te.sum() == 0: continue
        q = cq(sc[ca]); qs[te] = q
        for g in (True, False):
            cg, tg = ca & (hw == g), te & (hw == g)
            if tg.sum(): qm[tg] = q if cg.sum() < 10 else cq(sc[cg])
    return qs, qm

def align(path, ids):
    s = pd.read_parquet(path).set_index("subc_id")["predicted_probability"]
    if len(s) != len(ids) or not s.index.isin(ids).all() or s.index.duplicated().any():
        raise SystemExit(f"STOP: {path} does not cover exactly the modelled segments ({len(s)} rows, {len(ids)} segments)")
    return s.reindex(ids).to_numpy(float)

def surfaces(e, algo, track, L, ids):
    if track == "combined":
        return (np.load(RAW / e / f"benchmark_{algo}_combined.npy").astype(float),
                np.load(RAW / e / f"replicates_{algo}_combined_L{L}.npy").astype(float))
    cell = SENS / "replicate_surfaces" / f"{e}__{algo}__local_only__lowacc__L{L}"
    reps = sorted(cell.glob("rep_*.parquet")) if cell.exists() else []
    bpath = SENS / "gridb" / f"{e}_{algo}" / "surfaces" / f"{e}_{algo}_local_only_benchmark.parquet"
    done = (SENS / "gridb" / f"{e}_{algo}" / "results_raw.parquet").exists()
    if not done or len(reps) != 30 or not bpath.exists():
        return None
    return align(bpath, ids), np.stack([align(f, ids) for f in reps])

rng = np.random.default_rng(SEED)
panel, rclass, boot, info = [], [], [], []
for e in FOCAL:
    X = pd.read_parquet(RAW / e / "predictors.parquet"); ids = X.subc_id.to_numpy(); basin = X.basin_id.to_numpy()
    feats = X.drop(columns=["subc_id", "basin_id"])
    hw = feats.isna().sum(axis=1).to_numpy() >= MIN_MISSING
    rc = pd.read_csv(RAW / e / "segment_record_class.csv").set_index("subc_id").reindex(ids); cls = rc.record_class.to_numpy()
    ub = np.unique(basin); members = {u: np.flatnonzero(basin == u) for u in ub}
    draws = [np.concatenate([members[u] for u in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(B)]
    if e not in a.entities: continue
    # local predictors the local-only models were given (from the XGBoost/RF importance vectors) and their missingness
    loc_feats = set()
    for algo in ALGOS:
        p = SENS / "gridb" / f"{e}_{algo}" / "variable_importance_vectors.parquet"
        if p.exists(): loc_feats |= set(pd.read_parquet(p, columns=["variable"]).variable.unique())
    seen = [c for c in feats.columns if c in loc_feats]
    loc_missing = feats[seen].isna().any(axis=1).to_numpy() if seen else np.zeros(len(ids), bool)
    info.append(dict(entity=e, n=len(ids), n_headwater=int(hw.sum()), n_local_predictors=len(loc_feats), n_local_in_matrix=len(seen),
                     hw_with_missing_local=int((hw & loc_missing).sum()), nonhw_with_missing_local=int((~hw & loc_missing).sum())))
    for algo in ALGOS:
        for track in ("combined", "local_only"):
            for L in LEVELS:
                s = surfaces(e, algo, track, L, ids)
                if s is None:
                    print(f"  not yet: {e} {algo} {track} L{L}"); continue
                b, r = s
                lo, hi = np.quantile(r, ALPHA / 2, axis=0), np.quantile(r, 1 - ALPHA / 2, axis=0)
                pre = (b >= lo) & (b <= hi); bias = r.mean(0) - b; width = hi - lo
                qs, qm = lobo(b, lo, hi, basin, hw)
                std = (b >= lo - qs) & (b <= hi + qs); mon = (b >= lo - qm) & (b <= hi + qm)
                for subset, keep in (("all", np.ones(len(ids), bool)), ("complete_local", ~loc_missing)):
                    for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                        k = keep & g
                        panel.append(dict(entity=e, ensemble=algo, track=track, level=L, subset=subset, group=grp, n=int(k.sum()),
                                          cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean(),
                                          width_pre=np.median(width[k]), width_lobo=np.nanmedian((width + 2 * qs)[k]), width_mond=np.nanmedian((width + 2 * qm)[k])))
                for c in "ABC":
                    for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                        k = (cls == c) & g
                        rclass.append(dict(entity=e, ensemble=algo, track=track, level=L, record_class=c, group=grp, n=int(k.sum()),
                                           cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean()))
                if L != 20: continue
                def gap(sel, mask):
                    k = sel[mask[sel]]; h = hw[k]
                    return np.nan if h.sum() < 5 or (~h).sum() < 5 else pre[k][~h].mean() - pre[k][h].mean()
                for c in ("all", "C"):
                    mask = np.ones(len(ids), bool) if c == "all" else cls == c
                    vals = np.array([gap(sd, mask) for sd in draws]); q = np.nanpercentile(vals, [2.5, 97.5])
                    boot.append(dict(entity=e, ensemble=algo, track=track, level=L, record_class=c, gap=gap(np.arange(len(ids)), mask),
                                     lo=q[0], hi=q[1], includes_zero=bool(q[0] <= 0 <= q[1]), n_valid_draws=int(np.isfinite(vals).sum())))

panel, rclass, boot, info = map(pd.DataFrame, (panel, rclass, boot, info))
# consensus (Protocol B): combined from the main results, local only from sens_local_only_pb
cons = []
for track, path in (("combined", ROOT / "results" / "tables" / "protocol_b_headwater.csv"), ("local_only", PB / "protocol_b_headwater_local_only.csv")):
    d = pd.read_csv(path).rename(columns={"cov_before": "cov_pre", "cov_mondrian": "cov_mond"})
    d = d[d.entity.isin(a.entities)]
    d["ensemble"], d["track"], d["subset"] = "consensus", track, "all"; cons.append(d[["entity", "ensemble", "track", "level", "subset", "group", "n", "cov_pre", "cov_lobo", "cov_mond"]])
panel = pd.concat([panel] + cons, ignore_index=True)
for name, d in (("local_only_panel", panel), ("local_only_record_class", rclass), ("local_only_gap_bootstrap", boot), ("local_only_info", info)):
    d.to_csv(OUT / f"{name}.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
print("Local predictors and imputation (local-only models)"); print(info.to_string(index=False))
m = panel[panel.subset == "all"]
n_ent = m.groupby(["ensemble", "track", "level"]).entity.nunique() / 2
def table(d, cols):
    t = d.groupby(["ensemble", "track", "level", "group"])[cols].mean().unstack("group")
    for c in cols: t[(c, "gap")] = t[(c, "non_hw")] - t[(c, "headwater")]
    return t.sort_index(axis=1)
print("\nMean over entities (all segments)"); print(table(m, ["cov_pre", "cov_lobo", "cov_mond"]).round(3).to_string())
print("\nentities per cell:", n_ent.to_dict())
print("\nBias and width at 20%"); print(table(m[(m.level == 20) & m.ensemble.isin(ALGOS)], ["bias", "width_pre"]).round(3).to_string())
c = panel[(panel.subset == "complete_local") & (panel.track == "local_only")]
if len(c): print("\nLocal only, segments with complete local predictors"); print(table(c, ["cov_pre", "cov_lobo", "cov_mond"]).round(3).to_string())
print("\nPer entity, 20%, before / standard / Mondrian")
p = m[m.level == 20].copy(); p["v"] = p.apply(lambda r: f"{r.cov_pre:.3f}/{r.cov_lobo:.3f}/{r.cov_mond:.3f}", axis=1)
print(p.pivot_table(index=["ensemble", "entity"], columns=["track", "group"], values="v", aggfunc="first").to_string())
if len(boot):
    boot["txt"] = boot.apply(lambda r: f"{r.gap:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
    print("\nGap (non-HW minus HW) at 20%, 95% basin-bootstrap interval"); print(boot.pivot_table(index=["ensemble", "entity"], columns=["track", "record_class"], values="txt", aggfunc="first").to_string())
    print("intervals including zero:", boot.groupby(["ensemble", "track", "record_class"]).includes_zero.sum().to_dict())
r20 = rclass[rclass.level == 20]
if len(r20):
    print("\nRecord classes at 20%, coverage before (mean over entities)")
    t = r20.groupby(["ensemble", "track", "record_class", "group"]).cov_pre.mean().unstack("group"); t["gap"] = t.non_hw - t.headwater; print(t.round(3).to_string())
