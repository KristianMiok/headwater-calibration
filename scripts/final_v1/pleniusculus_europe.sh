#!/bin/bash
# Paper 9 (headwater calibration): models for Pacifastacus leniusculus (alien) without its records
# outside Europe, on the repaired table v1. Same code, settings and seeds as the EDS rerun of 28 Nov:
#   1. table v1 minus the alien P. leniusculus records outside Europe;
#   2. Protocol A: companion Grid B single pass (sdm-robustness v1.0), random forest and XGBoost,
#      combined track, low-accuracy axis, clean + 3/10/20%, 30 replicates, every surface kept;
#   3. Protocol B: predictor sets frozen on this table, then the four-member consensus.
# Restartable: finished steps are skipped. About 30 to 40 minutes on the Mac.
#
#   cd ~/Desktop/Papers/headwater-calibration && caffeinate -i bash scripts/final_v1/pleniusculus_europe.sh
#   bash scripts/final_v1/pleniusculus_europe.sh status
set -u
PAPERS="${PAPERS:-$HOME/Desktop/Papers}"
HERE="$(cd "$(dirname "$0")" && pwd)"
V1="$PAPERS/master_table_repaired_v1/combined_data_true_master_repaired_v1.csv"
MD5_V1=63999a8fd8cbfb5b70db94e29cf8997d
OUT="${OUT:-$PAPERS/headwater-calibration/data/interim/pleniusculus_europe_v1}"
UPSTREAM="$PAPERS/sdm-robustness-v1.0"
SINGLE="$PAPERS/sdm-robustness/data/interim/r2_rerun/rev2_eds_gridb_single_pass.py"
TSDM="$PAPERS/trustworthy-sdm"
PY="${PY:-$TSDM/.venv/bin/python}"
ENTITY="Pacifastacus leniusculus (alien)"
TABLE="$OUT/table_v1_pleniusculus_europe.csv"
mkdir -p "$OUT/logs"
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$OUT/progress.log"; }
die() { note "STOP: $*"; exit 1; }
md5of() { if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -c1-32; fi; }
step() {   # name, file that proves completion, command...
  local name="$1" proof="$2"; shift 2
  [ -e "$proof" ] && return 0
  local t0; t0=$(date +%s)
  if "$@" >"$OUT/logs/$name.log" 2>&1 && [ -e "$proof" ]; then note "ok      $name $(( $(date +%s) - t0 ))s"
  else note "FAILED  $name $(( $(date +%s) - t0 ))s   see $OUT/logs/$name.log"; exit 1; fi
}
if [ "${1:-}" = status ]; then
  cat "$OUT/progress.log" 2>/dev/null; echo "replicate surfaces: $(ls "$OUT"/replicate_surfaces/*/rep_*.parquet 2>/dev/null | wc -l | tr -d ' ') of 180"
  echo "consensus cells: $(ls -d "$OUT"/replicate_surfaces_protocol_b/*/ 2>/dev/null | wc -l | tr -d ' ') of 12"; exit 0
fi
[ -x "$PY" ] || die "no Python at $PY"
[ -f "$SINGLE" ] || die "single-pass script not found: $SINGLE"
[ -f "$UPSTREAM/scripts/run_task5_entity.py" ] || die "companion code v1.0 not found: $UPSTREAM"
[ "$(md5of "$V1")" = "$MD5_V1" ] || die "$V1 is not table v1"
note "start | python $PY | output $OUT"
step table "$TABLE" "$PY" "$HERE/make_pleniusculus_europe_table.py" "$V1" "$TABLE"
for A in xgboost random_forest; do
  step "gridb_$A" "$OUT/gridb_$A/results_raw.parquet" \
    "$PY" -W ignore "$SINGLE" --upstream "$UPSTREAM" --surfaces "$OUT/replicate_surfaces" -- \
      --entity "$ENTITY" --grid B --data-path "$TABLE" --algorithms "$A" --tracks combined \
      --axes lowacc --levels 0 3 10 20 --n-replicates-default 30 --output-dir "$OUT/gridb_$A"
done
step freeze "$OUT/protocol_b_predictor_sets.json" \
  env TS_MASTER_CSV="$TABLE" "$PY" -W ignore "$HERE/freeze_one_entity.py" "$TSDM/r2/scripts/freeze_predictor_sets.py" "$ENTITY" "$OUT/protocol_b_predictor_sets.json"
step protocol_b "$OUT/replicate_surfaces_protocol_b/Pacifastacus_leniusculus_alien__consensus__combined__lowacc__L20/rep_03.parquet" \
  bash -c "cd '$TSDM/r2' && TS_MASTER_CSV='$TABLE' '$PY' -W ignore scripts/run_protocol_b.py --entities '$ENTITY' --master-csv '$TABLE' --predictor-sets '$OUT/protocol_b_predictor_sets.json' --surfaces-root '$OUT/replicate_surfaces_protocol_b'"
note "finished: $(ls "$OUT"/replicate_surfaces/*/rep_*.parquet | wc -l | tr -d ' ') replicate surfaces, $(ls -d "$OUT"/replicate_surfaces_protocol_b/*/ | wc -l | tr -d ' ') consensus cells"
