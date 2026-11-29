#!/usr/bin/env python3
"""Paper 9: the repaired table v1 without the records of the alien unit of Pacifastacus leniusculus
that lie outside Europe.

The alien unit of P. leniusculus (Status Alien or Introduced) has 63 clean presences in Japan and
North America on table v1; with them come 266 modelled segments in 14 basins outside Europe. The
paper is about European stream networks, so for this one unit the models are fitted without those
records. Nothing else changes: lines are copied as they are, only the dropped lines are left out.

Europe = longitude -12 to 45 E, latitude 34 to 72 N, on the original coordinates (lat_or, long_or).

Usage: make_pleniusculus_europe_table.py TABLE_V1.csv OUT.csv
"""
import csv, sys
from collections import Counter

SPECIES, ALIEN = "Pacifastacus leniusculus", {"Alien", "Introduced"}
def in_europe(lat, lon): return -12.0 < lon < 45.0 and 34.0 < lat < 72.0

def main(src, out):
    dropped, kept, regions = 0, 0, Counter()
    with open(src, encoding="utf-8", newline="") as f, open(out, "w", encoding="utf-8", newline="") as g:
        header = f.readline(); g.write(header)
        cols = next(csv.reader([header])); i_sp, i_st, i_lat, i_lon, i_acc = (cols.index(c) for c in ("Crayfish_scientific_name", "Status", "lat_or", "long_or", "Accuracy"))
        for line in f:
            r = next(csv.reader([line]))
            if r[i_sp] == SPECIES and r[i_st] in ALIEN and not in_europe(float(r[i_lat]), float(r[i_lon])):
                dropped += 1; lon = float(r[i_lon])
                regions[("East Asia" if lon > 100 else "North America" if lon < -30 else "other") + f", {r[i_acc]}"] += 1
                continue
            g.write(line); kept += 1
    print(f"kept {kept:,} records, dropped {dropped:,} records of the alien unit of {SPECIES} outside Europe: {dict(regions)}")
    if not 0 < dropped < 1000: sys.exit("STOP: unexpected number of dropped records")

if __name__ == "__main__":
    if len(sys.argv) != 3: sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
