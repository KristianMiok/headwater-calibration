#!/bin/bash
# Paper 9: every table, figure and number from the v1 runs, in order. Run from the repository root:
#   bash scripts/final_v1/run_analyses.sh            (PY=python to choose the interpreter)
# Inputs: ~/Desktop/Papers/sdm-robustness/data/interim/r2_run (EDS rerun, 28 Nov), trustworthy-sdm/r2
# (Protocol B), data/interim/pleniusculus_europe_v1 (P. leniusculus without its non-European records).
set -eu
PY="${PY:-python3}"; PAPERS="${PAPERS:-$HOME/Desktop/Papers}"
EU="data/interim/pleniusculus_europe_v1"; TABLE_EU="$EU/table_v1_pleniusculus_europe.csv"
step() { echo "== $1"; shift; "$@"; }
step "extract surfaces and predictors (data/raw)" $PY -W ignore scripts/final_v1/extract_v1.py --papers "$PAPERS"
pb_copy() {   # consensus cells of the combined track; P. leniusculus (alien) from the European run. No deletions.
  local NEW="data/replicate_surfaces_protocol_b.new.$(date +%s)"; mkdir -p "$NEW"
  for d in "$PAPERS"/trustworthy-sdm/r2/data/replicate_surfaces_protocol_b/*__consensus__combined__*; do
    case "$(basename "$d")" in Pacifastacus_leniusculus_alien__*) ;; *) cp -R "$d" "$NEW/";; esac
  done
  cp -R "$EU"/replicate_surfaces_protocol_b/Pacifastacus_leniusculus_alien__consensus__combined__* "$NEW/"
  [ -d data/replicate_surfaces_protocol_b ] && mv data/replicate_surfaces_protocol_b "data/interim/_replaced_protocol_b_$(date +%s)"
  mv "$NEW" data/replicate_surfaces_protocol_b
  echo "cells: $(ls -d data/replicate_surfaces_protocol_b/*/ | wc -l | tr -d ' ')"
}
step "Protocol B surfaces (combined track)" pb_copy
step "Tables 1, 2, S1, S4, S5" bash -c "$PY -W ignore scripts/reproduce_tables.py > results/tables/reproduce_tables_output.txt"
step "panel tables for Figures 1 and 3" $PY scripts/final_v1/panel_tables.py
step "Figures 1, 2, 3, S1; Table S2" bash -c "$PY -W ignore scripts/make_figures_dd.py > results/tables/make_figures_dd_output.txt"
step "record-class composition and check against the stored segments" bash -c "$PY -W ignore scripts/record_class_analysis.py --master $TABLE_EU > results/tables/record_class_analysis_output.txt"
step "record class and distance of every segment" $PY -W ignore scripts/final_v1/segment_classes.py --master $TABLE_EU
step "Tables S6, S7, S8" bash -c "$PY -W ignore scripts/final_v1/record_class_tables.py > results/tables/record_class_tables_output.txt"
step "Protocol B (Table 1, Results)" bash -c "$PY -W ignore scripts/protocol_b_headwater_analysis.py > results/tables/protocol_b_output.txt"
step "density control (Table S3)" bash -c "$PY -W ignore scripts/robustness_density_control.py > results/tables/density_control_output.txt"
step "map layers (Figure 4, Figure S2)" bash -c "$PY -W ignore scripts/export_map_layer.py > results/tables/export_map_layer_output.txt"
step "reg_id for the map layers" $PY -W ignore scripts/add_reg_id.py "$PAPERS/master_table_repaired_v1/combined_data_true_master_repaired_v1.csv"
step "numbers for Methods and legends" bash -c "$PY -W ignore scripts/final_v1/methods_numbers.py > results/tables/methods_numbers_output.txt"
step "local-only surfaces into data/raw (Results 3.7)" $PY -W ignore scripts/final_v1/extract_local_only.py
step "local-only analysis (Table 3, Tables S9 and S10)" bash -c "$PY -W ignore scripts/final_v1/local_only_analysis.py > results/tables/local_only_analysis_output.txt"
echo "done"
