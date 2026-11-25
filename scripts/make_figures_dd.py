#!/usr/bin/env python3
"""Figures 1-3 and S1 for the Diversity and Distributions submission.

Same data, axes, colours and ranges as make_paper_figures.py and
make_paper_figures_2_4.py; what changes:

  * entity labels: binomial in italics, status (pooled / alien) in roman
    parentheses, identical in every figure;
  * "population" -> "group" and "per-pixel" -> "per-segment" in titles/axes;
  * Figures 2 and S1 use the same headwater rule as every other table and
    figure in the paper (>= 20 missing predictors, as in export_map_layer.py
    and protocol_b_headwater_analysis.py). The older script used "any upstream
    predictor missing", which put 1.6-2.6% of the headwater group on the other
    side and made the group sizes disagree with Tables 1, 2, S1, S3 and S4.

Run from the repository root:
    uv run python scripts/make_figures_dd.py
Outputs go to results/figures_DD/ and results/tables/*_DD.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Same typeface as the original figures; mathtext italics drawn from the same family.
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--out", default=None, help="output dir (default <root>/results/figures_DD)")
ap.add_argument("--tables-out", default=None, help="tables dir (default <root>/results/tables)")
args = ap.parse_args()

ROOT = Path(args.root)
sys.path.insert(0, str(ROOT / "src"))
from sdm_geometry import analysis, calibration, id_estimation, io  # noqa: E402

DATA_ROOT = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
FIG = Path(args.out) if args.out else ROOT / "results" / "figures_DD"
TAB_OUT = Path(args.tables_out) if args.tables_out else TAB
FIG.mkdir(parents=True, exist_ok=True)
TAB_OUT.mkdir(parents=True, exist_ok=True)

MIN_MISSING = 20  # headwater rule used throughout the paper


def sci(name: str, status: str | None = None) -> str:
    """Italic binomial, roman status in parentheses."""
    genus, species = name.split()
    label = rf"$\mathit{{{genus}\ {species}}}$"
    if status:
        label += f" ({status})"
    return label


# key -> (binomial, status); order = alphabetical, as in the original figures
ENTITIES = [
    ("Astacus_astacus", "Astacus astacus", None),
    ("Austropotamobius_torrentium_pooled", "Austropotamobius torrentium", "pooled"),
    ("Faxonius_limosus_alien", "Faxonius limosus", "alien"),
    ("Pacifastacus_leniusculus_alien", "Pacifastacus leniusculus", "alien"),
]
LABEL = {k: sci(n, s) for k, n, s in ENTITIES}
PLAIN = {k: n + (f" ({s})" if s else "") for k, n, s in ENTITIES}
ALGOS = [("random_forest", "Random forest"), ("xgboost", "XGBoost")]
GROUPS = ["headwater", "non-headwater"]
GROUP_COLORS = {"headwater": "#d1495b", "non-headwater": "#30638e"}
TRACK, LEVEL, K = "combined", 20, 50

# ---------------------------------------------------------------- Figures 1 & 3
rf = pd.read_csv(TAB / "panel_mondrian.csv")
if "algorithm" not in rf.columns:
    rf.insert(0, "algorithm", "random_forest")
xgb = pd.read_csv(TAB / "panel_mondrian_xgboost.csv")
panel = pd.concat([rf, xgb], ignore_index=True)
panel["group"] = panel["group"].replace({"non_hw": "non-headwater"})

SCHEMES = [("cov_pre", "Before"), ("cov_lobo", "Standard\nLOBO"), ("cov_mond", "Mondrian\nLOBO")]
entities = sorted(panel["entity"].unique())
assert entities == [e[0] for e in ENTITIES], entities
eidx = {e: i for i, e in enumerate(entities)}
cmap = plt.get_cmap("tab10")
ecol = {e: cmap(i % 10) for i, e in enumerate(entities)}

fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharey=True)
for r, (algo, algo_label) in enumerate(ALGOS):
    for c, grp in enumerate(GROUPS):
        ax = axes[r, c]
        sub = panel[(panel["algorithm"] == algo) & (panel["group"] == grp)]
        for x, (col, _) in enumerate(SCHEMES):
            for _, row in sub.iterrows():
                off = (eidx[row["entity"]] - (len(entities) - 1) / 2) * 0.12
                ax.scatter(x + off, row[col], color=ecol[row["entity"]], s=36,
                           alpha=0.85, edgecolor="white", linewidth=0.4, zorder=3)
            ax.scatter(x, sub[col].mean(), marker="_", s=900, color="black", zorder=4)
        ax.axhline(0.95, ls="--", lw=1, color="grey", zorder=1)
        ax.set_xticks(range(len(SCHEMES)))
        ax.set_xticklabels([s[1] for s in SCHEMES])
        ax.set_ylim(0.55, 1.02)
        if c == 0:
            ax.set_ylabel(f"{algo_label}\n\nEmpirical coverage")
        if r == 0:
            ax.set_title(grp)
handles = [plt.Line2D([0], [0], marker="o", ls="", color=ecol[e], label=LABEL[e]) for e in entities]
fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Empirical coverage of 95% prediction intervals", y=0.98)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])
fig.savefig(FIG / "Fig_1.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", FIG / "Fig_1.png")

l20 = panel[panel["level"] == 20].copy()
fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharey=True)
xpos = {"headwater": 0, "non-headwater": 1}
for c, (algo, algo_label) in enumerate(ALGOS):
    ax = axes[c]
    sub = l20[l20["algorithm"] == algo]
    for _, row in sub.iterrows():
        x0 = xpos[row["group"]]
        ax.scatter(x0 - 0.12, row["infl_lobo"], color=ecol[row["entity"]], s=40, marker="o", zorder=3)
        ax.scatter(x0 + 0.12, row["infl_mond"], color=ecol[row["entity"]], s=40, marker="^", zorder=3)
        ax.plot([x0 - 0.12, x0 + 0.12], [row["infl_lobo"], row["infl_mond"]],
                color=ecol[row["entity"]], lw=0.8, alpha=0.6, zorder=2)
    ax.axhline(1.0, ls="--", lw=1, color="grey")
    ax.set_yscale("log")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["headwater", "non-headwater"])
    ax.set_title(algo_label)
    if c == 0:
        ax.set_ylabel("Median width inflation factor (log scale)")
shape_handles = [plt.Line2D([0], [0], marker="o", ls="", color="grey", label="Standard LOBO"),
                 plt.Line2D([0], [0], marker="^", ls="", color="grey", label="Mondrian LOBO")]
ent_handles = [plt.Line2D([0], [0], marker="s", ls="", color=ecol[e], label=LABEL[e]) for e in entities]
fig.legend(handles=shape_handles + ent_handles, loc="lower center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, -0.08))
fig.suptitle("Width inflation at 20% contamination: standard vs Mondrian LOBO", y=0.99)
fig.tight_layout(rect=[0, 0.02, 1, 0.95])
fig.savefig(FIG / "Fig_3.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", FIG / "Fig_3.png")


# ---------------------------------------------------------------- Figures 2 & S1
def headwater_mask(cell) -> np.ndarray:
    """Headwater = at least MIN_MISSING predictors missing (paper-wide rule)."""
    return np.isnan(cell.X).sum(axis=1) >= MIN_MISSING


bias_arrays, bias_summary, corr_records = {}, [], []
for ekey, _, _ in ENTITIES:
    rf_cell = io.load_cell(DATA_ROOT, ekey, "random_forest", TRACK, LEVEL)
    hw = headwater_mask(rf_cell)
    print(f"{PLAIN[ekey]}: headwater {int(hw.sum())}/{hw.size} ({100 * hw.mean():.2f}%)")
    for akey, alabel in ALGOS:
        cell = rf_cell if akey == "random_forest" else io.load_cell(DATA_ROOT, ekey, akey, TRACK, LEVEL)
        bias = cell.replicates.mean(axis=0) - cell.benchmark
        for grp, m in (("headwater", hw), ("non-headwater", ~hw)):
            b = bias[m]
            b = b[np.isfinite(b)]
            bias_arrays[(alabel, ekey, grp)] = b
            bias_summary.append({"entity": PLAIN[ekey], "algorithm": alabel, "group": grp,
                                 "mean_bias": float(b.mean()), "median_bias": float(np.median(b)),
                                 "q25": float(np.percentile(b, 25)), "q75": float(np.percentile(b, 75)),
                                 "n": int(b.size)})
    idr = id_estimation.estimate_local_id(rf_cell.X, k=K, method="twonn",
                                          standardise_X=True, return_density=True)
    calib = calibration.compute_per_pixel_calibration(
        replicate_predictions=rf_cell.replicates, benchmark=rf_cell.benchmark, alpha=0.05)
    for grp, m in (("headwater", hw), ("non-headwater", ~hw)):
        corr = analysis.correlate_id_with_calibration(
            id_values=idr.id_values[m], miscalibration=calib.miscalibrated[m],
            local_density=idr.local_density[m])
        corr_records.append({"entity": PLAIN[ekey], "key": ekey, "group": grp,
                             "spearman_rho": corr.spearman_rho, "n": corr.n_valid})

pd.DataFrame(bias_summary).to_csv(TAB_OUT / "figure2_bias_summary_DD.csv", index=False)
corr_df = pd.DataFrame(corr_records)
corr_df.drop(columns="key").to_csv(TAB_OUT / "figureS1_within_group_correlations_DD.csv", index=False)

keys = [e[0] for e in ENTITIES]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharey=True)
for c, (akey, alabel) in enumerate(ALGOS):
    ax = axes[c]
    for ei, ek in enumerate(keys):
        for j, grp in enumerate(GROUPS):
            vals = bias_arrays[(alabel, ek, grp)]
            pos = ei + (j - 0.5) * 0.32
            bp = ax.boxplot(vals, positions=[pos], widths=0.28, patch_artist=True, showfliers=False)
            for box in bp["boxes"]:
                box.set(facecolor=GROUP_COLORS[grp], alpha=0.75, edgecolor="black", linewidth=0.6)
            for med in bp["medians"]:
                med.set(color="black", linewidth=1.0)
            for wk in bp["whiskers"] + bp["caps"]:
                wk.set(color="black", linewidth=0.6)
    ax.axhline(0, ls="--", lw=1, color="grey")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([LABEL[k] for k in keys], rotation=25, ha="right", fontsize=8)
    ax.set_title(alabel)
    if c == 0:
        ax.set_ylabel("Per-segment bias (ensemble mean − benchmark)")
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=GROUP_COLORS[g], alpha=0.75, edgecolor="black") for g in GROUPS]
fig.legend(handles, GROUPS, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.suptitle("Per-segment bias by group at 20% contamination", y=0.99)
fig.tight_layout(rect=[0, 0.05, 1, 0.96])
fig.savefig(FIG / "Fig_2.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", FIG / "Fig_2.png")

fig, ax = plt.subplots(figsize=(9, 5))
x = np.arange(len(keys))
w = 0.38
for j, grp in enumerate(GROUPS):
    vals = [corr_df[(corr_df.key == k) & (corr_df.group == grp)]["spearman_rho"].iloc[0] for k in keys]
    ax.bar(x + (j - 0.5) * w, vals, width=w, color=GROUP_COLORS[grp], alpha=0.85,
           edgecolor="black", linewidth=0.6, label=grp)
ax.axhline(0, color="black", lw=0.8)
ax.set_xticks(x)
ax.set_xticklabels([LABEL[k] for k in keys], rotation=20, ha="right", fontsize=9)
ax.set_ylabel("Spearman ρ (local ID vs miscalibration)")
ax.set_title("Within-group local ID vs miscalibration (random forest, 20% contamination)")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(FIG / "Fig_S1.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("wrote", FIG / "Fig_S1.png")
print(corr_df.drop(columns="key").round(4).to_string(index=False))
