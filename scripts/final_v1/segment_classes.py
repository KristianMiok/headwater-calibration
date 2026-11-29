#!/usr/bin/env python3
"""Paper 9: record class of every modelled segment, and its distance to the entity's own low-accuracy
records. Needs the occurrence table the models were fitted on; writes data/raw/<entity>/segment_record_class.csv
(subc_id, record_class, km_to_own_low_accuracy), from which record_class_tables.py computes Tables S6-S8
without the occurrence table.

Classes: A, the segment is in the entity's own low-accuracy pool; B, it holds only low-accuracy records,
of other species; C, it holds at least one high-accuracy record. A takes precedence.
Distance: great-circle distance from the median position of the records on a segment to the nearest
segment of class A (km).

Usage: segment_classes.py --master TABLE.csv [--root REPO]
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("--master", required=True); ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
a = ap.parse_args(); RAW = Path(a.root) / "data" / "raw"
ENT = {"Astacus_astacus": ("Astacus astacus", None), "Austropotamobius_torrentium_pooled": ("Austropotamobius torrentium", None),
       "Faxonius_limosus_alien": ("Faxonius limosus", {"Alien", "Introduced"}), "Pacifastacus_leniusculus_alien": ("Pacifastacus leniusculus", {"Alien", "Introduced"})}
m = pd.read_csv(a.master, usecols=["subc_id", "Accuracy", "Crayfish_scientific_name", "Status", "lat_or", "long_or"], low_memory=False)
m["high"] = m.Accuracy.astype(str).eq("High")
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2)); x = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(x))
for e, (sp, st) in ENT.items():
    ids = pd.read_parquet(RAW / e / "predictors.parquet", columns=["subc_id"]).subc_id.to_numpy()
    own = m[(m.Crayfish_scientific_name == sp) & (m.Status.isin(st) if st else True)]
    own_low = np.isin(ids, own.subc_id[~own.high].unique())
    recs = m[m.subc_id.isin(set(ids))]; any_high = recs.groupby("subc_id").high.any().reindex(ids).fillna(False).to_numpy(bool)
    cls = np.where(own_low, "A", np.where(~any_high, "B", "C"))
    site = recs.groupby("subc_id")[["lat_or", "long_or"]].median().reindex(ids); lat, lon = site.lat_or.to_numpy(), site.long_or.to_numpy()
    A = np.flatnonzero(cls == "A"); dmin = np.full(len(ids), np.inf)
    for i in range(0, len(ids), 2000):
        dmin[i:i + 2000] = hav(lat[i:i + 2000, None], lon[i:i + 2000, None], lat[None, A], lon[None, A]).min(axis=1)
    pd.DataFrame({"subc_id": ids, "record_class": cls, "km_to_own_low_accuracy": np.round(dmin, 3)}).to_csv(RAW / e / "segment_record_class.csv", index=False)
    print(e, dict(zip(*np.unique(cls, return_counts=True))))
