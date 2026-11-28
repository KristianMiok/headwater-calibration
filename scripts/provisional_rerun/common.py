import os, sys, time, contextlib, pickle
@contextlib.contextmanager
def chdir(path):
    old = os.getcwd(); os.chdir(path)
    try: yield
    finally: os.chdir(old)
import numpy as np, pandas as pd
P = os.path.expanduser("~/mnt/Papers"); W = os.path.expanduser("~/work")
SR = f"{P}/sdm-robustness"; MASTER = f"{P}/filter_bias/data/raw/combined_data_true_master.csv"
sys.path.insert(0, f"{W}/stubs"); sys.path.insert(0, f"{SR}/src")
def load_master():
    cache = f"{W}/master_full.pkl"
    if os.path.exists(cache): return pd.read_pickle(cache)
    from sdm_robustness.io import load_master_table
    res = load_master_table(MASTER); m = res[0] if isinstance(res, tuple) else res
    m.to_pickle(cache); return m
def prepare(master, entity):
    from sdm_robustness.execution.runner import _prepare_entity_data
    with chdir(SR): return _prepare_entity_data(master, entity)
def kept_and_medians(benchmark, track="combined"):
    from sdm_robustness.pipeline.core import get_track_columns, clean_predictors
    kept = clean_predictors(benchmark, get_track_columns(benchmark, track)); return kept, benchmark[kept].median(numeric_only=True)
def surface(benchmark, pool, acc, kept, medians, level, seed, algo="random_forest"):
    """The final refit of fit_cv_cell: contaminated presences + background drawn from the accessible area, predicted on all of it."""
    from sdm_robustness.pipeline.core import contaminate_presence_set, build_model
    pres = contaminate_presence_set(benchmark=benchmark, contamination_pool=pool, level_pct=level, seed=seed)[["subc_id", "basin_id"] + kept].copy()
    pres[kept] = pres[kept].fillna(medians)
    a = acc[["subc_id", "basin_id"] + kept].copy(); a[kept] = a[kept].fillna(medians)
    neg = a.sample(n=min(int(round(len(pres) * 1.0)), len(a)), replace=False, random_state=int(seed))
    X = pd.concat([pres[kept], neg[kept]], axis=0); y = np.array([1] * len(pres) + [0] * len(neg))
    mdl = build_model(algo, seed=int(seed), n_jobs=-1); mdl.fit(X, y)
    return np.asarray(mdl.predict_proba(a[kept]))[:, -1], a["subc_id"].to_numpy()
ENT = {"Astacus_astacus": "Astacus astacus", "Austropotamobius_torrentium_pooled": "Austropotamobius torrentium (pooled)",
       "Faxonius_limosus_alien": "Faxonius limosus (alien)", "Pacifastacus_leniusculus_alien": "Pacifastacus leniusculus (alien)"}
def seeds(entity_name, algo="random_forest", level=20):
    d = pd.read_parquet(f"{P}/trustworthy-sdm/data/results/grid_b_merged/grid_b_results_raw_merged.parquet")
    d = d[(d.entity == entity_name) & (d.algorithm == algo) & (d.track == "combined")]
    rep = d[(d.axis == "lowacc") & (d.level == level)][["replicate", "seed"]].drop_duplicates().sort_values("replicate")
    b = d[(d.axis == "benchmark") & (d.level == 0)].seed.iloc[0]
    return int(b), [int(s) for s in rep.seed]

W_BLOCK_FIXED = ["WoCID", "basin_id", "subc_id", "reg_id", "strahler", "area_sqm", "sum_area_sqm"]
def repaired(m):
    """Realign the two column blocks of the master table: the block that holds WoCID and the hydrographic and
    environmental columns is put into WoCID order; the record block (coordinates, species, accuracy, status, year,
    snapped coordinates, distance, point attributes) stays where it is."""
    wcols = [c for c in m.columns if c in W_BLOCK_FIXED or c.startswith(("l_", "u_"))]
    key = (m.WoCID.str[:2] + m.WoCID.str[2:].str.zfill(6)).to_numpy(); order = np.argsort(key, kind="stable")
    out = m.copy()
    for c in wcols: out[c] = m[c].take(order).set_axis(m.index)
    return out
