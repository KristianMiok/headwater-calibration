#!/bin/bash
# Paper 9 (E&E version): sensitivity of the headwater result to the upstream-aggregated predictors.
# Refits the replicate ensembles with LOCAL predictors only (track local_only): the models never see
# an upstream predictor, so nothing is imputed for headwater segments. Same code, settings and seeds as
# the v1 runs (companion Grid B single pass, sdm-robustness v1.0): random forest and XGBoost,
# low-accuracy axis, clean + 3/10/20%, 30 replicates, every surface kept. Table: v1 without the 74
# non-European P. leniusculus records (identical to v1 for the other three entities).
# Restartable: finished steps are skipped. Roughly 1.5 to 2 hours on the Mac.
#
#   cd ~/Desktop/Papers/headwater-calibration && caffeinate -i bash scripts/final_v1/local_only_sensitivity.sh
#   bash scripts/final_v1/local_only_sensitivity.sh status
set -u
PAPERS="${PAPERS:-$HOME/Desktop/Papers}"
OUT="${OUT:-$PAPERS/headwater-calibration/data/interim/sens_local_only_v1}"
TABLE="$PAPERS/headwater-calibration/data/interim/pleniusculus_europe_v1/table_v1_pleniusculus_europe.csv"
MD5_TABLE=dd34e505
UPSTREAM="$PAPERS/sdm-robustness-v1.0"
SINGLE="$PAPERS/sdm-robustness/data/interim/r2_rerun/rev2_eds_gridb_single_pass.py"
PY="${PY:-$PAPERS/trustworthy-sdm/.venv/bin/python}"
ENTITIES=("Astacus astacus" "Austropotamobius torrentium (pooled)" "Faxonius limosus (alien)" "Pacifastacus leniusculus (alien)")
mkdir -p "$OUT/logs"
note() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*" | tee -a "$OUT/progress.log"; }
die() { note "STOP: $*"; exit 1; }
md5of() { if command -v md5 >/dev/null 2>&1; then md5 -q "$1"; else md5sum "$1" | cut -c1-32; fi; }
slug() { echo "$1" | sed -e 's/[()]//g' -e 's/ /_/g'; }
step() {   # name, file that proves completion, command...
  local name="$1" proof="$2"; shift 2
  [ -e "$proof" ] && return 0
  local t0; t0=$(date +%s)
  if "$@" >"$OUT/logs/$name.log" 2>&1 && [ -e "$proof" ]; then note "ok      $name $(( $(date +%s) - t0 ))s"
  else note "FAILED  $name $(( $(date +%s) - t0 ))s   see $OUT/logs/$name.log"; exit 1; fi
}
if [ "${1:-}" = status ]; then
  cat "$OUT/progress.log" 2>/dev/null
  echo "replicate surfaces: $(ls "$OUT"/replicate_surfaces/*/rep_*.parquet 2>/dev/null | wc -l | tr -d ' ') of 720"; exit 0
fi
[ -x "$PY" ] || die "no Python at $PY"
[ -f "$SINGLE" ] || die "single-pass script not found: $SINGLE"
[ -f "$UPSTREAM/scripts/run_task5_entity.py" ] || die "companion code v1.0 not found: $UPSTREAM"
[ -f "$TABLE" ] || die "table not found: $TABLE (run pleniusculus_europe.sh first)"
case "$(md5of "$TABLE")" in "$MD5_TABLE"*) ;; *) die "$TABLE is not the expected table";; esac
note "start | python $PY | output $OUT"
for E in "${ENTITIES[@]}"; do
  S=$(slug "$E")
  for A in xgboost random_forest; do
    step "${S}_$A" "$OUT/gridb/${S}_$A/results_raw.parquet" \
      "$PY" -W ignore "$SINGLE" --upstream "$UPSTREAM" --surfaces "$OUT/replicate_surfaces" -- \
        --entity "$E" --grid B --data-path "$TABLE" --algorithms "$A" --tracks local_only \
        --axes lowacc --levels 0 3 10 20 --n-replicates-default 30 --output-dir "$OUT/gridb/${S}_$A"
  done
done
note "finished: $(ls "$OUT"/replicate_surfaces/*/rep_*.parquet | wc -l | tr -d ' ') replicate surfaces"
