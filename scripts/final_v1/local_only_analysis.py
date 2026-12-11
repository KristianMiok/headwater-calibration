#!/usr/bin/env python3
"""Paper 9: the headwater analysis repeated on models fitted with local predictors only (Results 3.7, Table 3,
Tables S9 and S10, Text S4).

The local-only models never see an upstream-aggregated predictor, so no upstream value is imputed for headwater
segments. Headwater status (at least 20 missing predictors in the combined predictor matrix), river basins and
record classes are those of the main analysis. Coverage, bias, width and leave-one-basin-out calibration (standard
and Mondrian) are computed exactly as in reproduce_tables.py, record_class_tables.py and
protocol_b_headwater_analysis.py; the values with all predictors are recomputed here with the same code, for a
like-for-like comparison. Basin-bootstrap intervals use the seed and the resamples of record_class_tables.py
(Table S7).

Inputs: data/raw/<entity>/ (predictors.parquet, segment_record_class.csv, benchmark_<algo>_<track>.npy,
replicates_<algo>_<track>_L<level>.npy, local_only_predictors.txt) and data/replicate_surfaces_protocol_b/
(consensus cells of both tracks). Writes results/tables/local_only_panel.csv, local_only_record_class.csv,
local_only_gap_bootstrap.csv and local_only_info.csv, and prints the summary.
Usage: python scripts/final_v1/local_only_analysis.py
"""
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, PB, TAB = ROOT / "data" / "raw", ROOT / "data" / "replicate_surfaces_protocol_b", ROOT / "results" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
ALPHA, MIN_MISSING, B, SEED = 0.05, 20, 1000, 20261127
FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled", "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]
ALGOS, LEVELS, TRACKS = ("random_forest", "xgboost"), (3, 10, 20), ("combined", "local_only")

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

def consensus(e, track, L, ids):
    """Four-member consensus: members of the cell, benchmark = mean of the four clean-data members."""
    def cell(axis, lev):
        d = PB / f"{e}__consensus__{track}__{axis}__L{lev}"
        reps = sorted(d.glob("rep_*.parquet"))
        if len(reps) != 4: raise SystemExit(f"STOP: {d.name} has {len(reps)} members")
        m = pd.concat([pd.read_parquet(f).set_index("subc_id")["predicted_probability"] for f in reps], axis=1)
        if len(m) != len(ids) or not m.index.isin(ids).all(): raise SystemExit(f"STOP: {d.name} does not cover the modelled segments")
        return m.reindex(ids).to_numpy(float)
    return cell("benchmark", 0).mean(axis=1), cell("lowacc", L).T

rng = np.random.default_rng(SEED)
panel, rclass, boot, info = [], [], [], []
for e in FOCAL:
    X = pd.read_parquet(RAW / e / "predictors.parquet"); ids = X.subc_id.to_numpy(); basin = X.basin_id.to_numpy()
    feats = X.drop(columns=["subc_id", "basin_id"])
    hw = feats.isna().sum(axis=1).to_numpy() >= MIN_MISSING
    rc = pd.read_csv(RAW / e / "segment_record_class.csv").set_index("subc_id").reindex(ids); cls = rc.record_class.to_numpy()
    ub = np.unique(basin); members = {u: np.flatnonzero(basin == u) for u in ub}
    draws = [np.concatenate([members[u] for u in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(B)]
    loc = (RAW / e / "local_only_predictors.txt").read_text().split()
    seen = [c for c in feats.columns if c in set(loc)]
    loc_missing = feats[seen].isna().any(axis=1).to_numpy()
    info.append(dict(entity=e, n=len(ids), n_headwater=int(hw.sum()), n_local_predictors=len(loc), n_local_in_matrix=len(seen),
                     hw_with_missing_local=int((hw & loc_missing).sum()), nonhw_with_missing_local=int((~hw & loc_missing).sum())))
    for ens in ALGOS + ("consensus",):
        for track in TRACKS:
            for L in LEVELS:
                if ens == "consensus":
                    b, r = consensus(e, track, L, ids)
                else:
                    b = np.load(RAW / e / f"benchmark_{ens}_{track}.npy").astype(float)
                    r = np.load(RAW / e / f"replicates_{ens}_{track}_L{L}.npy").astype(float)
                lo, hi = np.quantile(r, ALPHA / 2, axis=0), np.quantile(r, 1 - ALPHA / 2, axis=0)
                pre = (b >= lo) & (b <= hi); bias = r.mean(0) - b; width = hi - lo
                qs, qm = lobo(b, lo, hi, basin, hw)
                std = (b >= lo - qs) & (b <= hi + qs); mon = (b >= lo - qm) & (b <= hi + qm)
                subsets = (("all", np.ones(len(ids), bool)),) + ((("complete_local", ~loc_missing),) if ens != "consensus" else ())
                for subset, keep in subsets:
                    for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                        k = keep & g
                        panel.append(dict(entity=e, ensemble=ens, track=track, level=L, subset=subset, group=grp, n=int(k.sum()),
                                          cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean(),
                                          width_pre=np.median(width[k]), width_lobo=np.nanmedian((width + 2 * qs)[k]), width_mond=np.nanmedian((width + 2 * qm)[k])))
                if ens == "consensus": continue
                for c in "ABC":
                    for grp, g in (("headwater", hw), ("non_hw", ~hw)):
                        k = (cls == c) & g
                        rclass.append(dict(entity=e, ensemble=ens, track=track, level=L, record_class=c, group=grp, n=int(k.sum()),
                                           cov_pre=pre[k].mean(), cov_lobo=std[k].mean(), cov_mond=mon[k].mean(), bias=bias[k].mean()))
                if L != 20: continue
                def gap(sel, mask):
                    k = sel[mask[sel]]; h = hw[k]
                    return np.nan if h.sum() < 5 or (~h).sum() < 5 else pre[k][~h].mean() - pre[k][h].mean()
                for c in ("all", "C"):
                    mask = np.ones(len(ids), bool) if c == "all" else cls == c
                    vals = np.array([gap(sd, mask) for sd in draws]); q = np.nanpercentile(vals, [2.5, 97.5])
                    boot.append(dict(entity=e, ensemble=ens, track=track, level=L, record_class=c, gap=gap(np.arange(len(ids)), mask),
                                     lo=q[0], hi=q[1], includes_zero=bool(q[0] <= 0 <= q[1]), n_valid_draws=int(np.isfinite(vals).sum())))

panel, rclass, boot, info = map(pd.DataFrame, (panel, rclass, boot, info))
for name, d in (("local_only_panel", panel), ("local_only_record_class", rclass), ("local_only_gap_bootstrap", boot), ("local_only_info", info)):
    d.to_csv(TAB / f"{name}.csv", index=False)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
def table(d, cols):
    t = d.groupby(["ensemble", "track", "level", "group"])[cols].mean().unstack("group")
    for c in cols: t[(c, "gap")] = t[(c, "non_hw")] - t[(c, "headwater")]
    return t.sort_index(axis=1)
m = panel[panel.subset == "all"]
print("Local predictors and imputation (local-only models)"); print(info.to_string(index=False))
print("\nTable 3 and Results 3.7: mean over the four entities"); print(table(m, ["cov_pre", "cov_lobo", "cov_mond"]).round(3).to_string())
print("\nBias and width at 20%"); print(table(m[(m.level == 20) & m.ensemble.isin(ALGOS)], ["bias", "width_pre"]).round(3).to_string())
c = panel[(panel.subset == "complete_local") & (panel.track == "local_only")]
d = c.merge(m[m.track == "local_only"], on=["entity", "ensemble", "track", "level", "group"], suffixes=("", "_all"))
print("\nLocal only, excluding segments with missing local predictors: largest change in mean coverage",
      round(max((table(c, [k])[k] - table(m[(m.track == "local_only") & m.ensemble.isin(ALGOS)], [k])[k]).abs().max().max() for k in ("cov_pre", "cov_lobo", "cov_mond")), 4))
print("\nTable S9: per entity, 20%, before / standard / Mondrian")
p = m[m.level == 20].copy(); p["v"] = p.apply(lambda r: f"{r.cov_pre:.3f}/{r.cov_lobo:.3f}/{r.cov_mond:.3f}", axis=1)
print(p.pivot_table(index=["ensemble", "entity"], columns=["track", "group"], values="v", aggfunc="first").to_string())
boot["txt"] = boot.apply(lambda r: f"{r.gap:.3f} [{r.lo:.3f}, {r.hi:.3f}]", axis=1)
print("\nTable S10: gap (non-HW minus HW) at 20%, 95% basin-bootstrap interval")
print(boot.pivot_table(index=["ensemble", "entity"], columns=["track", "record_class"], values="txt", aggfunc="first").to_string())
print("intervals including zero:", boot.groupby(["ensemble", "track", "record_class"]).includes_zero.sum().to_dict())
t = rclass[rclass.level == 20].groupby(["ensemble", "track", "record_class", "group"]).cov_pre.mean().unstack("group"); t["gap"] = t.non_hw - t.headwater
print("\nRecord classes at 20%, coverage before (mean over entities)"); print(t.round(3).to_string())
