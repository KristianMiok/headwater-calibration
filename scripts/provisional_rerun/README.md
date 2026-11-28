# Provisional reruns of 27 Nov 2026

These scripts were used in a Linux sandbox (Python 3.10, scikit-learn 1.5.2, xgboost 2.1.4) to find out
what is wrong with `combined_data_true_master.csv` and whether the results of the headwater paper survive
the correction. The numbers they produce are provisional; the final ones come from the pipeline run in the
pinned environment on the repaired table.

## What is wrong with the table

It is a row misalignment, not a set of individual wrong identifiers. The table consists of a record block
(coordinates, species, accuracy, status, year, snapped coordinates, distance, point attributes) and an
environment block (WoCID, basin and sub-catchment identifiers, hydrographic attributes, predictors). In the
environment block five rows (WH7059, WJ4037, WJ4038, WK9827, WK9859) stand after WL0066 and not at their
place in the WoCID sequence. Between WH7060 and WK9859 (33,004 rows) each record is therefore joined to the
environment of the record 1, 3, 4 or 5 rows further down; 30,485 records (26.5%) carried another record's
sub-catchment. `scripts/repair_master_table.py` puts the environment block into WoCID order. After the
repair no record lies far from the other records with the same identifier (before: 12,128).

An earlier attempt of the same day removed 9,365 flagged records ("corr2"). It caught less than a third of
the affected records and is superseded; its tables are kept in `results/tables/provisional_corrected/`
only as a record.

## Files

- `find_row_offset.py`        shows the offset between the two blocks along the file.
- `common.py`                 master table loader, `repaired()`, and the refit of the surface model exactly as in
                              the last step of `fit_cv_cell` (same seeds).
- `runner.py`                 job runner; kind `orig`, `rep` (repaired table), `corr2`, `strict`.
- `evalrun.py`                coverage before and after calibration by headwater status and record class.
- `extra.py`                  training-set composition, basin bootstrap of the headwater gap, bias by distance
                              to the entity's own low-accuracy records (`KIND=rep python extra.py`).
- `check_map_grids.py`        which map grid the low-accuracy coordinates sit on (TK25 quadrants on the DHDN
                              datum, UTM 10 km on ETRS89 and ED50, LAEA 10 km, Gauss-Krueger, degree grids);
                              needs `pyproj`.
- `check_map_grids_figure4.py` the same for the eastern part of the Figure 4 layer (A. torrentium, basin 1173482).
- `check_repaired_table.py`   the five moved WoCIDs, exposure of the focal entities, segments outside Europe,
                              basin for Figure 4.

Paths point to the sandbox (`~/mnt/Papers`, `~/work`); change `P` and `W` in `common.py` to run elsewhere.
Results on the repaired table: `results/tables/provisional_repaired/`.
