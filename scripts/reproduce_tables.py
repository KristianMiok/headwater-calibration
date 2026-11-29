"""Recompute the reported coverage, bias and width values from the stored surfaces.

Run from the archive root:

    python scripts/reproduce_tables.py

Needs numpy, pandas and pyarrow only. Runs in about a minute.

Covers Tables 1 and 2 and the values quoted in Results 3.1, 3.3 and 3.4 of the
manuscript, and Tables S1, S4 and S5 of the Supporting Information.

Writes to results/tables/ (or to --out):

    reproduced_panel.csv            one row per entity x ensemble x contamination
                                    level x headwater rule x group
    reproduced_table_S1.csv         all eight entities (random forest, 20%)
    sensitivity_headwater_rule.csv  Table S5

and prints the largest absolute difference from the stored tables
panel_mondrian.csv, panel_mondrian_xgboost.csv and panel_headwater_summary.csv.

Definitions (Methods 2.3 to 2.5)
--------------------------------
Prediction interval   2.5% and 97.5% quantiles across the 30 replicate fits (which differ
                      in the draw of contaminating records, of pseudo-absences and in the seed).
Coverage              share of segments whose clean-data benchmark prediction
                      lies inside the interval.
Bias                  replicate mean minus benchmark.
Headwater, main rule  at least 20 missing predictors.
Headwater, stricter   at least one missing upstream-aggregated ("u_") predictor.
Conformal score       max(lower - benchmark, benchmark - upper, 0).
Standard calibration  leave-one-basin-out; one adjustment per held-out basin,
                      taken from all other basins. A fold is skipped if fewer
                      than 20 calibration segments remain.
Mondrian calibration  as above, with a separate adjustment for headwater and
                      non-headwater segments. A group with fewer than 10
                      calibration segments uses the pooled adjustment.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ALPHA = 0.05
MIN_MISSING = 20
LEVELS = (3, 10, 20)
ALGOS = ("random_forest", "xgboost")
FOCAL = [
    "Astacus_astacus",
    "Austropotamobius_torrentium_pooled",
    "Faxonius_limosus_alien",
    "Pacifastacus_leniusculus_alien",
]
NON_FOCAL = [
    "Austropotamobius_fulcisianus_pooled",
    "Pontastacus_leptodactylus_pooled",
    "Procambarus_clarkii_alien",
    "Procambarus_clarkii_native",
]
ID_COLS = {"subc_id", "basin_id"}

ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--out", default=None, help="output directory (default <root>/results/tables)")
args = ap.parse_args()
ROOT = Path(args.root)
RAW = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
OUT = Path(args.out) if args.out else TAB
OUT.mkdir(parents=True, exist_ok=True)


def load_predictors(entity: str):
    """Return (missing-predictor counts, missing upstream counts, basin ids, n features, n upstream)."""
    df = pd.read_parquet(RAW / entity / "predictors.parquet")
    feats = [c for c in df.columns if c not in ID_COLS]
    X = df[feats].to_numpy(float)
    upstream = [i for i, f in enumerate(feats) if f.startswith("u_")]
    n_missing = np.isnan(X).sum(axis=1)
    n_missing_up = np.isnan(X[:, upstream]).sum(axis=1) if upstream else np.zeros(len(df), int)
    return n_missing, n_missing_up, df["basin_id"].to_numpy(), len(feats), len(upstream)


def conformal_quantile(scores: np.ndarray, alpha: float = ALPHA) -> float:
    scores = np.asarray(scores)
    n = len(scores)
    rank = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, rank, method="higher"))


def scores(bench, lo, hi):
    return np.clip(np.maximum(lo - bench, bench - hi), 0, None)


def lobo_adjustments(bench, lo, hi, basin, headwater):
    """Additive interval adjustments per segment: standard and Mondrian."""
    n = len(bench)
    q_std = np.full(n, np.nan)
    q_mon = np.full(n, np.nan)
    for b in np.unique(basin):
        test = basin == b
        cal = ~test
        if cal.sum() < 20 or test.sum() == 0:
            continue
        q_pooled = conformal_quantile(scores(bench[cal], lo[cal], hi[cal]))
        q_std[test] = q_pooled
        for is_hw in (True, False):
            cal_g = cal & (headwater == is_hw)
            test_g = test & (headwater == is_hw)
            if test_g.sum() == 0:
                continue
            if cal_g.sum() < 10:
                q_mon[test_g] = q_pooled
            else:
                q_mon[test_g] = conformal_quantile(scores(bench[cal_g], lo[cal_g], hi[cal_g]))
    return q_std, q_mon


# ---------------------------------------------------------------- focal panel
rows = []
info = []
for entity in FOCAL:
    n_missing, n_missing_up, basin, n_feat, n_up = load_predictors(entity)
    rules = {"main": n_missing >= MIN_MISSING, "stricter": n_missing_up > 0}
    info.append(dict(
        entity=entity, n=len(basin), n_predictors=n_feat, n_upstream_predictors=n_up,
        n_basins=len(np.unique(basin)),
        n_headwater_main=int(rules["main"].sum()),
        pct_headwater_main=100 * rules["main"].mean(),
        n_headwater_stricter=int(rules["stricter"].sum()),
        pct_fully_observed=100 * (n_missing == 0).mean(),
    ))
    for algo in ALGOS:
        bench = np.load(RAW / entity / f"benchmark_{algo}_combined.npy").astype(float)
        for level in LEVELS:
            reps = np.load(RAW / entity / f"replicates_{algo}_combined_L{level}.npy").astype(float)
            lo = np.quantile(reps, ALPHA / 2, axis=0)
            hi = np.quantile(reps, 1 - ALPHA / 2, axis=0)
            width = hi - lo
            bias = reps.mean(axis=0) - bench
            covered = (bench >= lo) & (bench <= hi)
            for rule, hw in rules.items():
                q_std, q_mon = lobo_adjustments(bench, lo, hi, basin, hw)
                cov_std = (bench >= lo - q_std) & (bench <= hi + q_std)
                cov_mon = (bench >= lo - q_mon) & (bench <= hi + q_mon)
                w_std = width + 2 * q_std
                w_mon = width + 2 * q_mon
                for group, m in (("headwater", hw), ("non_hw", ~hw)):
                    rows.append(dict(
                        entity=entity, algorithm=algo, level=level, rule=rule, group=group,
                        n=int(m.sum()),
                        cov_pre=covered[m].mean(),
                        cov_lobo=cov_std[m].mean(),
                        cov_mond=cov_mon[m].mean(),
                        bias_mean=bias[m].mean(),
                        width_pre=np.median(width[m]),
                        width_lobo=np.nanmedian(w_std[m]),
                        width_mond=np.nanmedian(w_mon[m]),
                        total_width_lobo=np.nansum(w_std[m]),
                        total_width_mond=np.nansum(w_mon[m]),
                    ))

panel = pd.DataFrame(rows)
panel["infl_lobo"] = panel.width_lobo / panel.width_pre
panel["infl_mond"] = panel.width_mond / panel.width_pre
panel.to_csv(OUT / "reproduced_panel.csv", index=False)
main = panel[panel.rule == "main"]

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
print("Segments, predictors and headwater shares (Methods 2.1 and 2.3)")
print(pd.DataFrame(info).round(1).to_string(index=False))
print(f"Total segments: {sum(i['n'] for i in info):,}")

# ------------------------------------------------- check against stored tables
stored = []
for algo, name in (("random_forest", "panel_mondrian.csv"), ("xgboost", "panel_mondrian_xgboost.csv")):
    path = TAB / name
    if path.exists():
        s = pd.read_csv(path)
        s["algorithm"] = algo
        stored.append(s)
if stored:
    stored = pd.concat(stored)
    both = main.merge(stored, on=["entity", "algorithm", "level", "group"], suffixes=("", "_stored"))
    print("\nLargest absolute difference from the stored panel tables "
          f"({len(both)} rows; expected below 1e-12)")
    for col in ("cov_pre", "cov_lobo", "cov_mond", "width_pre", "width_lobo", "width_mond", "infl_lobo", "infl_mond"):
        if col + "_stored" in both:
            print(f"  {col:11s} {(both[col] - both[col + '_stored']).abs().max():.1e}")

# ----------------------------------------------------------- Tables 1, 2, S4
print("\nTable 1. Coverage by contamination level (mean of the four entities)")
t1 = main.groupby(["algorithm", "level", "group"])[["cov_pre", "cov_lobo", "cov_mond"]].mean()
print(t1.round(3).to_string())

print("\nTable 2. Bias and median interval width at 20% contamination")
t2 = main[main.level == 20].pivot(index=["algorithm", "entity"], columns="group", values=["bias_mean", "width_pre"])
print(t2.round(3).to_string())

print("\nTable S4. Width-inflation factors at 20% contamination")
t4 = main[main.level == 20].pivot(index=["algorithm", "entity"], columns="group", values=["infl_lobo", "infl_mond"])
print(t4.round(3).to_string())
tot = main[main.level == 20].groupby(["algorithm", "entity"])[["total_width_lobo", "total_width_mond"]].sum()
tot["change_pct"] = 100 * (tot.total_width_mond / tot.total_width_lobo - 1)
print("\nTotal interval width, Mondrian relative to standard calibration (Results 3.4)")
print(tot.round(1).to_string())

# ------------------------------------------------------------------ Table S5
s5 = (panel.groupby(["algorithm", "level", "rule", "group"])[["cov_pre", "cov_lobo", "cov_mond"]]
      .mean().reset_index())
s5.to_csv(OUT / "sensitivity_headwater_rule.csv", index=False)
print("\nTable S5. Coverage before calibration under the two headwater rules (mean of the four entities)")
print(s5.pivot(index=["algorithm", "level"], columns=["rule", "group"], values="cov_pre").round(3).to_string())
a = panel[panel.rule == "main"].set_index(["entity", "algorithm", "level", "group"])
c = panel[panel.rule == "stricter"].set_index(["entity", "algorithm", "level", "group"])
diff = (s5[s5.rule == "stricter"].set_index(["algorithm", "level", "group"])[["cov_pre", "cov_lobo", "cov_mond"]]
        - s5[s5.rule == "main"].set_index(["algorithm", "level", "group"])[["cov_pre", "cov_lobo", "cov_mond"]])
print(f"Largest change in mean coverage between rules: {diff.abs().to_numpy().max():.4f}")

# ------------------------------------------------------------------ Table S1
rows = []
for entity in FOCAL + NON_FOCAL:
    n_missing, _, _, n_feat, n_up = load_predictors(entity)
    hw = n_missing >= MIN_MISSING
    bench = np.load(RAW / entity / "benchmark_random_forest_combined.npy").astype(float)
    level = 20 if (RAW / entity / "replicates_random_forest_combined_L20.npy").exists() else 10   # a unit whose pool is too small for 20%
    reps = np.load(RAW / entity / f"replicates_random_forest_combined_L{level}.npy").astype(float)
    lo = np.quantile(reps, ALPHA / 2, axis=0)
    hi = np.quantile(reps, 1 - ALPHA / 2, axis=0)
    missed = ~((bench >= lo) & (bench <= hi))
    bias = reps.mean(axis=0) - bench
    width = hi - lo
    rows.append(dict(
        entity=entity, level=level, n_total=len(bench), n_predictors=n_feat, n_upstream_predictors=n_up,
        pct_hw=100 * hw.mean(),
        miscalib_hw=missed[hw].mean() if hw.any() else np.nan,
        miscalib_non_hw=missed[~hw].mean(),
        bias_hw=bias[hw].mean() if hw.any() else np.nan,
        bias_non_hw=bias[~hw].mean(),
        width_hw=width[hw].mean() if hw.any() else np.nan,
        width_non_hw=width[~hw].mean(),
    ))
s1 = pd.DataFrame(rows)
s1.to_csv(OUT / "reproduced_table_S1.csv", index=False)
print("\nTable S1. All eight entities (random forest, 20% contamination)")
print(s1.round(3).to_string(index=False))
path = TAB / "panel_headwater_summary.csv"
if path.exists():
    old = pd.read_csv(path).set_index("entity")
    new = s1.set_index("entity")
    cols = [c for c in new.columns if c in old.columns]
    print(f"Largest absolute difference from panel_headwater_summary.csv: "
          f"{(new.loc[old.index, cols] - old[cols]).abs().to_numpy().max():.1e}")

print(f"\nWrote reproduced_panel.csv, reproduced_table_S1.csv and sensitivity_headwater_rule.csv to {OUT}")
