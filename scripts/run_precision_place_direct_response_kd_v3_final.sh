#!/usr/bin/env bash
set -euo pipefail

ROOT="$(
  cd "$(
    dirname "${BASH_SOURCE[0]}"
  )/.."
  pwd
)"

cd "$ROOT"

PY="$ROOT/.venv-lerobot/bin/python"

EVAL="$ROOT/scripts/evaluate_smolvla_precision_place_direct_response_v3.py"

PROTOCOL="$ROOT/configs/evaluation/precision_place_direct_response_kd_v3_final.yaml"

RESULT_ROOT="$ROOT/results/precision_place_direct_response_kd_v3/final"

POSITIONS=(
  0.220
  0.230
  0.240
  0.250
  0.260
)

VARIATIONS=(
  h00 h01 h02 h03 h04
  h05 h06 h07 h08 h09
  h10 h11 h12 h13 h14
  h15 h16 h17 h18 h19
)

SEEDS=(
  20270131
  20270132
  20270133
  20270134
  20270135
)

run_policy () {
  local name="$1"
  local checkpoint="$2"

  local output="$RESULT_ROOT/$name"
  local summary="$output/trial_summary.csv"

  local done=0

  if [[ -f "$summary" ]]; then
    done="$(
      awk 'END {print NR-1}' \
        "$summary"
    )"
  fi

  echo
  echo "========================================"
  echo "$name"
  echo "========================================"
  echo "already completed: $done / 500"

  if [[ "$done" -eq 500 ]]; then
    echo "SKIP: already complete"
    return
  fi

  if [[ "$done" -gt 500 ]]; then
    echo "ERROR: too many rows"
    exit 1
  fi

  "$PY" \
    "$EVAL" \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$output" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 406 \
    --resume

  local after

  after="$(
    awk 'END {print NR-1}' \
      "$summary"
  )"

  if [[ "$after" -ne 500 ]]; then
    echo "ERROR: $name completed $after / 500"
    exit 1
  fi

  echo "$name: 500/500 PASS"
}

run_policy \
  matched_control \
  "$ROOT/outputs/train/precision_place_direct_response_kd_v3/matched_control/checkpoints/000010/pretrained_model"

run_policy \
  direct_response_lambda100 \
  "$ROOT/outputs/train/precision_place_direct_response_kd_v3/direct_response_lambda100/checkpoints/000010/pretrained_model"

echo
echo "ALL DIRECT RESPONSE KD V3 FINAL EVALUATIONS COMPLETE"
