#!/usr/bin/env python3
"""Paper 9: build data/raw/<entity>/ from the v1 reruns, in the layout the analysis scripts read.

For each entity: predictors.parquet (subc_id, basin_id and the predictors the models were given,
rows sorted by subc_id), benchmark_<algo>_combined.npy, replicates_<algo>_combined_L<level>.npy
(30 x n). Predictors come from the companion data preparation (sdm-robustness v1.0) on the table
the models were fitted on; surfaces come from the runs of 28 Nov (EDS rerun, all units) and, for
Pacifastacus leniusculus (alien), from the run restricted to European records.

Every surface must cover exactly the modelled segments of its entity, or the script stops.

Usage: extract_v1.py [--papers ~/Desktop/Papers] [--entities DIR ...] [--root REPO]
"""
import argparse, contextlib, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--papers", default=os.path.expanduser("~/Desktop/Papers"))
ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
ap.add_argument("--entities", nargs="*", default=None)
ap.add_argument("--plen-global", action="store_true", help="take P. leniusculus from the global-unit run (for tests only)")
a = ap.parse_args()
PAPERS, ROOT = Path(a.papers), Path(a.root)
sys.path.insert(0, str(PAPERS / "sdm-robustness-v1.0" / "src"))
try:
    from loguru import logger; logger.remove()
except Exception:
    pass

V1 = PAPERS / "master_table_repaired_v1" / "combined_data_true_master_repaired_v1.csv"
RUN = PAPERS / "sdm-robustness" / "data" / "interim" / "r2_run"
EU = ROOT / "data" / "interim" / "pleniusculus_europe_v1"
ENT = {"Astacus_astacus": "Astacus astacus", "Austropotamobius_fulcisianus_pooled": "Austropotamobius fulcisianus (pooled)",
       "Austropotamobius_torrentium_pooled": "Austropotamobius torrentium (pooled)", "Faxonius_limosus_alien": "Faxonius limosus (alien)",
       "Pacifastacus_leniusculus_alien": "Pacifastacus leniusculus (alien)", "Pontastacus_leptodactylus_pooled": "Pontastacus leptodactylus (pooled)",
       "Procambarus_clarkii_alien": "Procambarus clarkii (alien)", "Procambarus_clarkii_native": "Procambarus clarkii (native)"}
ALGOS, LEVELS, TRACK = ("random_forest", "xgboost"), (3, 10, 20), "combined"

def sources(d):
    if d == "Pacifastacus_leniusculus_alien" and not a.plen_global:
        return (EU / "table_v1_pleniusculus_europe.csv",
                lambda algo: EU / f"gridb_{algo}" / "surfaces" / f"{d}_{algo}_{TRACK}_benchmark.parquet",
                lambda algo, L: EU / "replicate_surfaces" / f"{d}__{algo}__{TRACK}__lowacc__L{L}")
    return (V1, lambda algo: RUN / "results_repaired_v1" / "grid_b_full" / f"{d}_rfxgb" / "surfaces" / f"{d}_{algo}_{TRACK}_benchmark.parquet",
            lambda algo, L: RUN / "replicate_surfaces_repaired_v1" / f"{d}__{algo}__{TRACK}__lowacc__L{L}")

_masters = {}
def master(path):
    if path not in _masters:
        from sdm_robustness.io import load_master_table
        r = load_master_table(str(path)); _masters[path] = r[0] if isinstance(r, tuple) else r
    return _masters[path]

def align(df, ids, what):
    s = df.set_index("subc_id")["predicted_probability"]
    if len(s) != len(ids) or not s.index.isin(ids).all() or s.index.duplicated().any():
        sys.exit(f"STOP: {what} does not cover exactly the modelled segments ({len(s)} rows, {len(ids)} segments)")
    return s.reindex(ids).to_numpy(float)

@contextlib.contextmanager
def chdir(p):
    o = os.getcwd(); os.chdir(p)
    try: yield
    finally: os.chdir(o)

from sdm_robustness.execution.runner import _prepare_entity_data
from sdm_robustness.pipeline.core import get_track_columns, clean_predictors
log = []
for d in (a.entities or list(ENT)):
    table, bench_path, cell_dir = sources(d)
    with chdir(PAPERS / "sdm-robustness-v1.0"):
        prep = _prepare_entity_data(master(table), ENT[d])
    bench, acc = prep["benchmark"], prep["accessible_area"]
    kept = clean_predictors(bench, get_track_columns(bench, TRACK))
    X = acc[["subc_id", "basin_id"] + kept].sort_values("subc_id").reset_index(drop=True)
    ids = X.subc_id.to_numpy()
    out = ROOT / "data" / "raw" / d; out.mkdir(parents=True, exist_ok=True)
    X.to_parquet(out / "predictors.parquet", index=False)
    line = [f"{d}: table {table.name}, clean {len(bench):,}, pool {len(prep['lowacc_pool']):,}, modelled {len(ids):,}, predictors {len(kept)}"]
    for algo in ALGOS:
        np.save(out / f"benchmark_{algo}_{TRACK}.npy", align(pd.read_parquet(bench_path(algo)), ids, f"{d} {algo} benchmark"))
        for L in LEVELS:
            c = cell_dir(algo, L); reps = sorted(c.glob("rep_*.parquet")) if c.exists() else []
            if not reps:
                line.append(f"{algo} L{L}: no surfaces (level not reachable)"); continue
            if len(reps) != 30: sys.exit(f"STOP: {c.name} has {len(reps)} replicates")
            np.save(out / f"replicates_{algo}_{TRACK}_L{L}.npy", np.stack([align(pd.read_parquet(f), ids, f.name) for f in reps]))
    print(" | ".join(line), flush=True); log.append(" | ".join(line))
with open(ROOT / "data" / "raw" / "EXTRACTION_LOG.txt", "a") as f:
    f.write("\n".join(log) + "\n")
