#!/usr/bin/env python3
"""Repair the row misalignment in combined_data_true_master.csv.

What is wrong
-------------
The table consists of two column blocks that were bound together row by row:

  record block       lat_or, long_or, Accuracy, Crayfish_scientific_name, Status, Year_of_record,
                     lat_snap, long_snap, hylak_id, is_coastal, distance_m, ab_200m, ab_500m, ab_1000m
  environment block  WoCID, basin_id, subc_id, reg_id, strahler, area_sqm, sum_area_sqm and all
                     predictors (l_*, u_*)

In the environment block five rows (WoCID WH7059, WJ4037, WJ4038, WK9827, WK9859) do not stand at
their place in the WoCID sequence but after WL0066. The record block has no such gap. Between
WH7060 and WK9859 (33,004 rows) every row therefore joins the record of one place with the
identifier and the environment of the record 1, 3, 4 or 5 rows further down: 30,485 records
(26.5% of the table) carry the sub-catchment of another record, at a median distance of about 30 km.

The repair
----------
Put the environment block into WoCID order and leave the record block where it is. No record is
removed and no value is changed; 33,004 rows get the environment that belongs to them.

Checks made by this script (it stops if a decisive one fails)
-------------------------------------------------------------
1. WoCID is unique, and is in sequence everywhere except for the rows that are moved.
2. Before the repair thousands of records lie far from the other records that carry the same
   sub-catchment identifier; after the repair none does (threshold: 5 km and ten times the square
   root of the sub-catchment area, measured from the median position of the records with that
   identifier).
3. Attributes of a point (hylak_id, is_coastal, ab_*) agree among records at identical coordinates
   only when they stay with the record block; attributes of a sub-catchment agree among records
   with the same identifier after the repair.
4. Lines outside the 33,004 rows are copied unchanged, so the repaired file differs from the
   original only in those rows.
5. The written file is read back and compared with what was intended.

Usage
-----
    python repair_master_table.py --master /path/to/combined_data_true_master.csv \
                                  --out    /path/to/combined_data_true_master_repaired_v1.csv
Writes the repaired table and, next to it, <out stem>_repair_report.txt and
<out stem>_changed_rows.csv (WoCID, old and new sub-catchment and basin for every changed row).
"""
import argparse, csv, hashlib, io, sys
from pathlib import Path
import numpy as np, pandas as pd

RECORD_BLOCK = ["lat_or", "long_or", "Accuracy", "Crayfish_scientific_name", "Status", "Year_of_record",
                "lat_snap", "long_snap", "hylak_id", "is_coastal", "distance_m", "ab_200m", "ab_500m", "ab_1000m"]
ENV_FIXED = ["WoCID", "basin_id", "subc_id", "reg_id", "strahler", "area_sqm", "sum_area_sqm"]
EXPECTED_ROWS, EXPECTED_MOVED = 115191, 33004


def md5(path, chunk=1 << 22):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def hav(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(a))


def far_from_own_identifier(subc, lat, lon, area):
    d = pd.DataFrame({"s": subc, "lat": lat, "lon": lon})
    g = d.groupby("s")
    dist = hav(d.lat.to_numpy(), d.lon.to_numpy(), g.lat.transform("median").to_numpy(), g.lon.transform("median").to_numpy())
    return dist > np.maximum(5.0, 10.0 * np.sqrt(area) / 1000.0)


def conflicts(by, values):
    return int((pd.DataFrame({"by": by, "v": values}).groupby("by").v.nunique(dropna=False) > 1).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--master", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true", help="write even if the row counts differ from the table this was written for")
    a = ap.parse_args()
    src, out = Path(a.master), Path(a.out)
    rep = []
    def say(*x):
        line = " ".join(str(v) for v in x); print(line, flush=True); rep.append(line)

    say("source:", src.name, "| md5", md5(src))
    with open(src, "r", encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    eol = "\r\n" if lines[0].endswith("\r") else "\n"
    lines = [x.rstrip("\r") for x in lines]
    header = next(csv.reader([lines[0]])); body = lines[1:]; n = len(body)
    cols = header
    pred = [c for c in cols if c.startswith(("l_", "u_"))]
    env = [c for c in cols if c in ENV_FIXED or c in pred]
    rec = [c for c in cols if c not in env]
    say(f"rows {n:,} | columns {len(cols)} | record block {len(rec)} | environment block {len(env)} ({len(pred)} predictors)")
    unknown = [c for c in rec if c not in RECORD_BLOCK]
    if unknown or len(env) != len(ENV_FIXED) + len(pred):
        sys.exit(f"STOP: unexpected columns {unknown}; the block definition has to be checked before repairing.")
    is_env = np.array([c in set(env) for c in cols])

    num = pd.read_csv(src, usecols=["WoCID", "lat_or", "long_or", "lat_snap", "long_snap", "subc_id", "basin_id", "area_sqm", "strahler",
                                    "Crayfish_scientific_name", "hylak_id", "is_coastal", "ab_200m", "ab_500m", "ab_1000m", pred[0]],
                      dtype={"WoCID": str, "subc_id": str, "basin_id": str, "Crayfish_scientific_name": str}, low_memory=False)
    if len(num) != n:
        sys.exit(f"STOP: {n:,} lines but {len(num):,} records; the file has line breaks inside fields and cannot be repaired line by line.")
    wocid = num.WoCID.to_numpy()
    if any(not body[i].startswith(wocid[i] + ",") and not body[i].startswith('"' + wocid[i] + '"') for i in (0, n // 2, n - 1)):
        sys.exit("STOP: WoCID is not the first field of each line.")

    # check 1: WoCID
    if num.WoCID.duplicated().any():
        sys.exit("STOP: WoCID is not unique.")
    key = np.array([w[:2] + w[2:].zfill(6) for w in wocid])
    order = np.argsort(key, kind="stable")              # order[i] = row that holds the environment block of record block row i
    moved = np.flatnonzero(order != np.arange(n))
    out_of_place = wocid[np.flatnonzero(key[1:] < key[:-1]) + 1]
    say(f"check 1, rows whose environment block is not at its place in the WoCID sequence: {len(moved):,}"
        + (f" (WoCID {wocid[moved.min()]} to {wocid[moved.max()]} as they stand in the file)" if len(moved) else ""))
    say("         WoCID standing directly after a larger one:", list(out_of_place))
    if (n != EXPECTED_ROWS or len(moved) != EXPECTED_MOVED) and not a.force:
        sys.exit("STOP: this is not the table the repair was written for (use --force only after checking the report above).")

    # check 2: identifier against position, before and after
    lat, lon = num.lat_or.to_numpy(float), num.long_or.to_numpy(float)
    subc0, subc1 = num.subc_id.to_numpy(), num.subc_id.to_numpy()[order]
    area0 = num.area_sqm.to_numpy(float); area1 = area0[order]
    f0 = far_from_own_identifier(subc0, lat, lon, area0); f1 = far_from_own_identifier(subc1, lat, lon, area1)
    say(f"check 2, records far from the other records with the same sub-catchment identifier: before {f0.sum():,} ({f0.mean():.2%}), after {f1.sum():,} ({f1.mean():.2%})")
    tab = pd.DataFrame({"batch": [w[:2] for w in wocid], "before": f0, "after": f1}).groupby("batch").mean().mul(100).round(2)
    say("         per cent by WoCID batch:"); say(tab.T.to_string())
    if f1.sum() > f0.sum() * 0.02 and not a.force:
        sys.exit("STOP: the repair does not remove the inconsistency.")

    # check 3: point attributes stay with the coordinates; environment stays with the identifier
    site = (num.lat_or.astype(str) + "_" + num.long_or.astype(str)).to_numpy()
    for c in ("hylak_id", "is_coastal", "ab_200m", "ab_500m", "ab_1000m"):
        v = num[c].to_numpy()
        say(f"check 3, {c}: sites with conflicting values {conflicts(site, v)} when kept with the record block, {conflicts(site, v[order])} if moved with the environment block")
    for c in ("basin_id", "strahler", pred[0]):
        say(f"         {c}: identifiers with conflicting values after the repair {conflicts(subc1, num[c].to_numpy()[order])} (must be 0)")

    changed = np.flatnonzero(subc0 != subc1)
    slat, slon = num.lat_snap.to_numpy(float), num.long_snap.to_numpy(float)
    inv = np.empty(n, int); inv[order] = np.arange(n)   # record block row whose environment stood in row i
    disp = hav(slat, slon, slat[inv], slon[inv])
    say(f"records that carried the sub-catchment of another record: {len(changed):,} ({len(changed) / n:.1%}); another basin: {(num.basin_id.to_numpy() != num.basin_id.to_numpy()[order]).sum():,}")
    say(f"distance to the place whose environment they carried: median {np.median(disp[changed]):.1f} km; more than 50 km {np.mean(disp[changed] > 50):.1%}; more than 1,000 km {np.mean(disp[changed] > 1000):.1%}")

    # write: untouched lines are copied as they are; moved rows are put together field by field
    def fields(i):
        return next(csv.reader([body[i]]))
    def join(fl):
        buf = io.StringIO(); csv.writer(buf, lineterminator="").writerow(fl); return buf.getvalue()
    probe = [i for i in (0, 1, n // 3, n // 2, n - 1) if i not in set(moved.tolist())]
    same_format = all(join(fields(i)) == body[i] for i in probe)
    say("check 4, a line taken apart and put together again equals the original line:", "yes" if same_format else "NO (values are copied unchanged; only quoting differs in the repaired rows)")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write(lines[0] + eol)
        for i in range(n):
            if order[i] == i:
                f.write(body[i] + eol)
            else:
                r, e = fields(i), fields(order[i])
                if len(r) != len(cols) or len(e) != len(cols):
                    sys.exit(f"STOP: line {i + 2} does not have {len(cols)} fields.")
                f.write(join([e[j] if is_env[j] else r[j] for j in range(len(cols))]) + eol)
    back = pd.read_csv(out, usecols=["WoCID", "subc_id", "lat_or"], dtype=str)
    ok = len(back) == n and (back.WoCID.to_numpy() == wocid[order]).all() and (back.subc_id.to_numpy() == subc1).all() and (back.lat_or.astype(float).to_numpy() == lat).all()
    say("check 5, the written file read back: WoCID in sequence, identifiers as repaired, coordinates in place:", "yes" if ok else "NO")
    if not ok:
        sys.exit("STOP: the written file is not what was intended; do not use it.")
    say("written:", out.name, "| md5", md5(out), f"| rows {n:,}")
    pd.DataFrame({"WoCID": wocid[order][changed], "WoCID_in_this_row_before": wocid[changed],
                  "Crayfish_scientific_name": num.Crayfish_scientific_name.to_numpy()[changed],
                  "lat_or": lat[changed], "long_or": lon[changed],
                  "subc_id_before": subc0[changed], "subc_id_after": subc1[changed],
                  "basin_id_before": num.basin_id.to_numpy()[changed], "basin_id_after": num.basin_id.to_numpy()[order][changed],
                  "km_between": np.round(disp[changed], 2)}).to_csv(out.with_name(out.stem + "_changed_rows.csv"), index=False)
    out.with_name(out.stem + "_repair_report.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
