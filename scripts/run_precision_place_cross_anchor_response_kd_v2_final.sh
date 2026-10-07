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

EVAL="$ROOT/scripts/evaluate_smolvla_precision_place_cross_anchor_v2.py"

PROTOCOL="$ROOT/configs/evaluation/precision_place_cross_anchor_response_kd_v2_final.yaml"

RESULT_ROOT="$ROOT/results/precision_place_cross_anchor_response_kd_v2/final"

POSITIONS=(
  0.220
  0.230
  0.240
  0.250
  0.260
)

VARIATIONS=(
  f00 f01 f02 f03 f04
  f05 f06 f07 f08 f09
  f10 f11 f12 f13 f14
  f15 f16 f17 f18 f19
)

SEEDS=(
  20261211
  20261212
  20261213
  20261214
  20261215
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
  "$ROOT/outputs/train/precision_place_cross_anchor_response_kd_v2/matched_control/checkpoints/000010/pretrained_model"

run_policy \
  cross_response_alpha100 \
  "$ROOT/outputs/train/precision_place_cross_anchor_response_kd_v2/cross_response_alpha100/checkpoints/000010/pretrained_model"

echo
echo "ALL CROSS-ANCHOR RESPONSE KD V2 FINAL EVALUATIONS COMPLETE"
