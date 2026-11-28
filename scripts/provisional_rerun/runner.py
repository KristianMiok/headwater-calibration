import sys, os, time, pickle, numpy as np, pandas as pd, traceback
from common import *
import logging
try:
    from loguru import logger; logger.remove()
except Exception: pass
OUT = f"{W}/rerun"; LOG = open(f"{W}/runner.log", "a"); T_START = time.time(); BUDGET = float(os.environ.get('BUDGET', '150'))
def save(path, arr):
    tmp = path + '.tmp.npy'; np.save(tmp, arr); os.replace(tmp, path)
def out_of_time(): return time.time() - T_START > BUDGET
def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=LOG, flush=True)
def table(kind):
    m = load_master()
    if kind == "orig": return m
    if kind == "rep": return pd.read_pickle(f"{W}/master_repaired.pkl")
    fl = pd.read_pickle(f"{W}/flags_v2.pkl")
    if kind == "corr2": return m[~(fl.flag1 | fl.flag2).values].copy()
    if kind == "strict": return m[~fl.batch.isin(["WH", "WI", "WJ", "WK"]).values].copy()
    raise ValueError(kind)
_prep = {}
def prep(kind, e):
    key = (kind, e)
    if key in _prep: return _prep[key]
    path = f"{OUT}/{kind}/{e}/prep.pkl"
    if os.path.exists(path): _prep[key] = pickle.load(open(path, "rb")); return _prep[key]
    p = prepare(table(kind), ENT[e]); kept, med = kept_and_medians(p["benchmark"])
    cols = ["subc_id", "basin_id"] + kept
    d = dict(bench=p["benchmark"][cols].copy(), low=p["lowacc_pool"][cols].copy(), snap=p["snap_pool"][cols].copy(), acc=p["accessible_area"][cols].copy(), kept=kept, med=med)
    os.makedirs(os.path.dirname(path), exist_ok=True); pickle.dump(d, open(path, "wb")); _prep[key] = d
    log(f"prep {kind} {e}: clean {len(d['bench'])}, low {len(d['low'])}, acc {len(d['acc'])}, kept {len(kept)}")
    return d
jobs = []
for spec in sys.argv[1:]:                      # kind:algo:level
    parts = spec.split(":"); kind, algo, level = parts[:3]
    short = {"aa": "Astacus_astacus", "at": "Austropotamobius_torrentium_pooled", "fl": "Faxonius_limosus_alien", "pl": "Pacifastacus_leniusculus_alien"}
    ents = [short[x] for x in parts[3].split(",")] if len(parts) > 3 else list(ENT)
    for e in ents: jobs.append((kind, e, algo, int(level)))
for kind, e, algo, level in jobs:
    try:
        d = prep(kind, e); bseed, rseeds = seeds(ENT[e], algo, level)
        base = f"{OUT}/{kind}/{e}/{algo}"; os.makedirs(f"{base}/L{level}", exist_ok=True)
        if not os.path.exists(f"{base}/bench.npy"):
            s, ids = surface(d["bench"], d["snap"], d["acc"], d["kept"], d["med"], 0, bseed, algo); save(f"{base}/bench.npy", s); save(f"{OUT}/{kind}/{e}/ids.npy", ids)
        t0 = time.time()
        for r, sd in enumerate(rseeds):
            f = f"{base}/L{level}/rep_{r:02d}.npy"
            if os.path.exists(f): continue
            if out_of_time(): log('budget reached'); sys.exit(0)
            s, _ = surface(d["bench"], d["low"], d["acc"], d["kept"], d["med"], level, sd, algo); save(f, s)
        if time.time() - t0 > 0.5: log(f"done {kind} {e} {algo} L{level} in {time.time()-t0:.0f}s")
    except Exception as ex:
        log(f"FAILED {kind} {e} {algo} L{level}: {type(ex).__name__}: {str(ex)[:200]}")
log("ALL DONE", " ".join(sys.argv[1:]))
