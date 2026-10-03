#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCREEN="scripts/screen_smolvla_xy_capability_map_v1.py"
PI05_SCREEN="scripts/screen_pi05_xy_capability_map_v1.py"

FIXTURE="configs/trajectory/grasp_variations_x_local_kd_selective_v1_independent_eval.json"

ROOT="results/x_local_kd_selective_v1/independent_evaluation"
FORMAL="$ROOT/formal"
LOG="$ROOT/formal_run.log"

POSITIONS=(
  0.220
  0.225
  0.230
  0.235
  0.240
  0.245
  0.250
  0.255
  0.260
)

VARIATIONS=(
  sel00
  sel01
  sel02
  sel03
  sel04
  sel05
  sel06
  sel07
  sel08
  sel09
)

SEEDS=(
  20270221
  20270222
  20270223
)

FROZEN_CKPT="outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model"

MATCHED_CKPT="outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000015/pretrained_model"

NAIVE_CKPT="outputs/train/x_local_kd_screening_v2/naive_pointwise_kd/checkpoints/000015/pretrained_model"

SELECTIVE_CKPT="outputs/train/x_local_kd_selective_v1/selective_kd/checkpoints/000015/pretrained_model"

PI05_CKPT="outputs/train/pi05_teacher_dense_x_v2/checkpoints/030000/pretrained_model"


for path in \
  "$PY" \
  "$PI05_PY" \
  "$SMOL_SCREEN" \
  "$PI05_SCREEN" \
  "$FIXTURE"
do
  test -e "$path"
done

for ckpt in \
  "$FROZEN_CKPT" \
  "$MATCHED_CKPT" \
  "$NAIVE_CKPT" \
  "$SELECTIVE_CKPT" \
  "$PI05_CKPT"
do
  test -d "$ckpt"
done

mkdir -p "$FORMAL"

exec > >(tee -a "$LOG") 2>&1


completed_rows () {
  local summary="$1"

  if [[ ! -f "$summary" ]]; then
    echo 0
    return
  fi

  awk 'END {print NR-1}' "$summary"
}


run_smol () {
  local name="$1"
  local checkpoint="$2"

  local output="$FORMAL/$name"
  local summary="$output/trial_summary.csv"

  local done
  done="$(completed_rows "$summary")"

  echo
  echo "========================================"
  echo "policy=$name"
  echo "========================================"
  echo "already completed: $done / 270"

  if [[ "$done" -eq 270 ]]; then
    echo "SKIP: policy already complete"
    return
  fi

  "$PY" \
    "$SMOL_SCREEN" \
    --variation-fixture "$FIXTURE" \
    --object-y 0 \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    --resume

  local after
  after="$(completed_rows "$summary")"

  if [[ "$after" -ne 270 ]]; then
    echo "ERROR: $name completed $after / 270"
    exit 1
  fi

  echo "$name: 270/270 PASS"
}


run_pi05 () {
  local name="$1"
  local checkpoint="$2"

  local output="$FORMAL/$name"
  local summary="$output/trial_summary.csv"

  local done
  done="$(completed_rows "$summary")"

  echo
  echo "========================================"
  echo "policy=$name"
  echo "========================================"
  echo "already completed: $done / 270"

  if [[ "$done" -eq 270 ]]; then
    echo "SKIP: policy already complete"
    return
  fi

  "$PI05_PY" \
    "$PI05_SCREEN" \
    --variation-fixture "$FIXTURE" \
    --object-y 0 \
    --checkpoint "$checkpoint" \
    --output "$output" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    --resume

  local after
  after="$(completed_rows "$summary")"

  if [[ "$after" -ne 270 ]]; then
    echo "ERROR: $name completed $after / 270"
    exit 1
  fi

  echo "$name: 270/270 PASS"
}


echo "=== SELECTIVE KD V1 INDEPENDENT EVALUATION ==="
echo "positions=${POSITIONS[*]}"
echo "variations=sel00-sel09"
echo "seeds=${SEEDS[*]}"
echo "trials/policy=270"
echo "policies=5"
echo "total=1350"

run_smol \
  frozen_smolvla \
  "$FROZEN_CKPT"

run_smol \
  matched_control_15 \
  "$MATCHED_CKPT"

run_smol \
  naive_pointwise_kd_15 \
  "$NAIVE_CKPT"

run_smol \
  selective_kd_15 \
  "$SELECTIVE_CKPT"

run_pi05 \
  pi05_reference \
  "$PI05_CKPT"


echo
echo "=== FINAL COUNTS ==="

total=0

for policy in \
  frozen_smolvla \
  matched_control_15 \
  naive_pointwise_kd_15 \
  selective_kd_15 \
  pi05_reference
do
  summary="$FORMAL/$policy/trial_summary.csv"
  n="$(completed_rows "$summary")"

  echo "$policy: $n / 270"

  if [[ "$n" -ne 270 ]]; then
    echo "ERROR: incomplete policy: $policy"
    exit 1
  fi

  total=$((total + n))
done

if [[ "$total" -ne 1350 ]]; then
  echo "ERROR: expected 1350, got $total"
  exit 1
fi

echo
echo "TOTAL: 1350/1350"
echo "SELECTIVE KD V1 INDEPENDENT EVALUATION ROLLOUTS COMPLETE"
