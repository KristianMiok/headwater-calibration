#!/usr/bin/env python3
"""Paper 9: put the local-only surfaces into the layout the analysis scripts (and the review archive) read.

For each focal entity: data/raw/<entity>/benchmark_<algo>_local_only.npy and replicates_<algo>_local_only_L<level>.npy
(30 x n, rows of predictors.parquet), from data/interim/sens_local_only_v1 (random forest, XGBoost); and
data/raw/<entity>/local_only_predictors.txt, the local predictors the local-only models were given. The consensus
cells of the local-only track (data/interim/sens_local_only_pb) are copied into data/replicate_surfaces_protocol_b,
next to the combined-track cells. Nothing is deleted. Every surface must cover exactly the modelled segments.
Usage: python scripts/final_v1/extract_local_only.py
"""
import shutil, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
RAW, SENS, PB = ROOT / "data" / "raw", ROOT / "data" / "interim" / "sens_local_only_v1", ROOT / "data" / "interim" / "sens_local_only_pb"
PBOUT = ROOT / "data" / "replicate_surfaces_protocol_b"
FOCAL = ["Astacus_astacus", "Austropotamobius_torrentium_pooled", "Faxonius_limosus_alien", "Pacifastacus_leniusculus_alien"]

def align(path, ids):
    s = pd.read_parquet(path).set_index("subc_id")["predicted_probability"]
    if len(s) != len(ids) or not s.index.isin(ids).all() or s.index.duplicated().any():
        sys.exit(f"STOP: {path} does not cover exactly the modelled segments ({len(s)} rows, {len(ids)} segments)")
    return s.reindex(ids).to_numpy(float)

for e in FOCAL:
    ids = pd.read_parquet(RAW / e / "predictors.parquet", columns=["subc_id"]).subc_id.to_numpy()
    feats = set()
    for algo in ("random_forest", "xgboost"):
        g = SENS / "gridb" / f"{e}_{algo}"
        if not (g / "results_raw.parquet").exists(): sys.exit(f"STOP: run not finished for {e} {algo}")
        np.save(RAW / e / f"benchmark_{algo}_local_only.npy", align(g / "surfaces" / f"{e}_{algo}_local_only_benchmark.parquet", ids))
        for L in (3, 10, 20):
            reps = sorted((SENS / "replicate_surfaces" / f"{e}__{algo}__local_only__lowacc__L{L}").glob("rep_*.parquet"))
            if len(reps) != 30: sys.exit(f"STOP: {e} {algo} L{L} has {len(reps)} replicates")
            np.save(RAW / e / f"replicates_{algo}_local_only_L{L}.npy", np.stack([align(f, ids) for f in reps]))
        feats |= set(pd.read_parquet(g / "variable_importance_vectors.parquet", columns=["variable"]).variable.unique())
    (RAW / e / "local_only_predictors.txt").write_text("\n".join(sorted(feats)) + "\n")
    for d in sorted(PB.glob(f"{e}__consensus__local_only__*")):
        if not (PBOUT / d.name).exists(): shutil.copytree(d, PBOUT / d.name)
    print(f"{e}: {len(ids):,} segments, {len(feats)} local predictors", flush=True)
print("consensus cells:", len(list(PBOUT.glob("*__consensus__*"))))
