# headwater-calibration (anonymised for review)

Code and stored prediction surfaces for the manuscript on contamination-induced
calibration failure of species distribution models at stream-network headwaters and
its correction by group-conditional (Mondrian) conformal calibration. Anonymised for
double-anonymous peer review.

## What is here

| Path | Content |
|---|---|
| `data/raw/<entity>/predictors.parquet` | One row per stream segment: segment id, basin id and the predictors used by the models |
| `data/raw/<entity>/benchmark_<ensemble>_combined.npy` | Clean-data benchmark prediction per segment |
| `data/raw/<entity>/replicates_<ensemble>_combined_L<3,10,20>.npy` | 30 replicate fits x segments at 3, 10 and 20% contamination (the fits differ in the draw of contaminating records, the draw of pseudo-absences and the seed) |
| `data/raw/<entity>/benchmark_<ensemble>_local_only.npy`, `replicates_<ensemble>_local_only_L<3,10,20>.npy` | The same for models fitted with local-scale predictors only (focal entities; Results 3.7) |
| `data/raw/<entity>/local_only_predictors.txt` | The local predictors given to the local-only models |
| `data/raw/<entity>/segment_record_class.csv` | Record class of every modelled segment (A, B, C) and its distance to the entity's own low-accuracy records (focal entities) |
| `data/replicate_surfaces_protocol_b/` | Consensus-ensemble surfaces (four algorithms), with all predictors (`__combined__`) and, for the four focal entities, with local predictors only (`__local_only__`) |
| `results/tables/`, `results/figures_DD/` | Stored outputs of the scripts below |
| `scripts/`, `src/sdm_geometry/`, `tests/` | Analysis code and tests |

The four focal entities have random forest and XGBoost surfaces at all three
contamination levels. The other four entities have random forest surfaces at 20%
only (one of them at 10%, because its pool of low-accuracy records is too small for
20%); they appear in Table S1.

The surfaces were fitted on the occurrence table after correction of a row
misalignment between occurrence records and environmental data;
`scripts/repair_master_table.py` documents the correction. The occurrence records
themselves are not included (World of Crayfish database).

## Setup

Python 3.10 or later.

    pip install -e .

`scripts/reproduce_tables.py` needs only numpy, pandas and pyarrow.

## Which script gives which result

Run every script from this directory.

| Result in the manuscript | Command | Output |
|---|---|---|
| Tables 1 and 2; values in Results 3.1, 3.4 and 3.5; Tables S1, S4 and S5 | `python scripts/reproduce_tables.py` | `results/tables/reproduced_panel.csv`, `reproduced_table_S1.csv`, `sensitivity_headwater_rule.csv` |
| Figures 1, 2, 3 and S1; Table S2 | `python scripts/make_figures_dd.py` | `results/figures_DD/`, `results/tables/figure2_bias_summary_DD.csv`, `figureS1_within_group_correlations_DD.csv` |
| Results 3.3; Table S3 (sparse sampling of predictor space) | `python scripts/robustness_density_control.py` | `results/tables/robustness_density_control.csv` |
| Results 3.6 (consensus ensemble) | `python scripts/protocol_b_headwater_analysis.py` | `results/tables/protocol_b_headwater.csv` |
| Results 3.2; Tables S6, S7 and S8 (record classes) | `python scripts/final_v1/record_class_tables.py` | `results/tables/record_class_coverage.csv`, `record_class_gap_bootstrap.csv`, `record_class_distance_to_pool.csv` |
| Results 3.7; Table 3; Tables S9 and S10; Text S4 (models with local predictors only) | `python scripts/final_v1/local_only_analysis.py` | `results/tables/local_only_panel.csv`, `local_only_record_class.csv`, `local_only_gap_bootstrap.csv`, `local_only_info.csv` |
| Layers behind Figures 4 and S2 | `python scripts/export_map_layer.py` | `results/tables/map_layer_*.csv` |
| Check of the pipeline on synthetic data of known structure | `python scripts/01_pilot_synthetic.py` | `results/tables/synthetic_*.csv` |
| Unit tests | `pytest` | |

`scripts/final_v1/extract_local_only.py` put the local-only surfaces into this layout
and is included for reference. `scripts/final_v1/panel_tables.py` writes `panel_mondrian.csv` and
`panel_mondrian_xgboost.csv` (the inputs of Figures 1 and 3) from the output of
`reproduce_tables.py`. `scripts/final_v1/segment_classes.py` derived
`segment_record_class.csv` from the occurrence table and is included for reference;
`results/tables/record_class_composition.csv` gives the composition of the training
sets. `scripts/final_v1/methods_numbers.py` gives the counts in Methods and in the
legends of Tables 1 and S1 and Figures 4 and S2 (`methods_numbers.csv`,
`no_high_share.csv`, `tk25_grid_shares.csv`, `figure4_basin_coverage.csv`,
`figureS2_counts.csv`); the parts that count occurrence records also need the
occurrence table.

The maps in Figures 4 and S2 were drawn in GIS software from the `map_layer_*.csv`
files. Their `reg_id` column (Hydrography90m regional unit) was added for cartography
and is not used in any analysis.

## Definitions

- Prediction interval: 2.5% and 97.5% quantiles across the 30 replicates.
- Coverage: share of segments whose clean-data benchmark prediction lies inside the
  interval. The reference is the benchmark model, not field observations.
- Headwater segment: at least 20 missing predictors. `reproduce_tables.py` repeats
  the analysis with a stricter rule (upstream-aggregated predictors missing) for
  Table S5.
- Conformal calibration: leave-one-basin-out split conformal, with one adjustment
  per held-out basin (standard) or one per group within it (Mondrian).

## Licence

Code: MIT (see `LICENSE`). Author names are withheld during peer review and will be
added to the public release.
