#!/usr/bin/env python3
"""Write results/tables/panel_mondrian.csv (random forest) and panel_mondrian_xgboost.csv, the inputs
of make_figures_dd.py (Figures 1 and 3), from results/tables/reproduced_panel.csv (main headwater rule).
Run after scripts/reproduce_tables.py."""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; T = ROOT / "results" / "tables"
p = pd.read_csv(T / "reproduced_panel.csv"); p = p[p["rule"] == "main"]
cols = ["entity", "level", "group", "cov_pre", "cov_lobo", "cov_mond", "width_pre", "width_lobo", "width_mond", "infl_lobo", "infl_mond"]
p[p.algorithm == "random_forest"][cols].to_csv(T / "panel_mondrian.csv", index=False)
p[p.algorithm == "xgboost"][["algorithm"] + cols].to_csv(T / "panel_mondrian_xgboost.csv", index=False)
print("wrote panel_mondrian.csv and panel_mondrian_xgboost.csv:", len(p), "rows")
