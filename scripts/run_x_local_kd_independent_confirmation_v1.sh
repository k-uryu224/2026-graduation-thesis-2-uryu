#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SMOL_PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCREEN="scripts/screen_smolvla_xy_independent_confirmation_v1.py"
PI05_SCREEN="scripts/screen_pi05_xy_independent_confirmation_v1.py"

FIXTURE="configs/trajectory/grasp_variations_x_local_kd_independent_confirmation_v1.json"

ROOT="results/x_local_kd_independent_confirmation_v1"
FORMAL="$ROOT/formal"
LOG="$ROOT/formal_run.log"

POSITIONS=(
  0.235
  0.240
  0.245
)

VARIATIONS=(
  ic00
  ic01
  ic02
  ic03
  ic04
  ic05
  ic06
  ic07
  ic08
  ic09
)

SEEDS=(
  20261221
  20261222
  20261223
)

mkdir -p "$FORMAL"

exec > >(
  tee -a "$LOG"
) 2>&1


run_smol () {
  local name="$1"
  local checkpoint="$2"
  local out="$FORMAL/$name"

  local resume_args=()

  if [ -d "$out" ]; then
    resume_args+=(--resume)
  fi

  echo
  echo "========================================"
  echo "policy=$name"
  echo "========================================"

  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/src" \
  "$SMOL_PY" \
    "$SMOL_SCREEN" \
    --variation-fixture "$FIXTURE" \
    --object-y 0.000 \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    "${resume_args[@]}"
}


run_pi05 () {
  local name="$1"
  local checkpoint="$2"
  local out="$FORMAL/$name"

  local resume_args=()

  if [ -d "$out" ]; then
    resume_args+=(--resume)
  fi

  echo
  echo "========================================"
  echo "policy=$name"
  echo "========================================"

  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/src" \
  "$PI05_PY" \
    "$PI05_SCREEN" \
    --variation-fixture "$FIXTURE" \
    --object-y 0.000 \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    "${resume_args[@]}"
}


echo "=== INDEPENDENT CONFIRMATION V1 ==="
echo "variations=ic00-ic09"
echo "seeds=20261221-20261223"

run_smol \
  frozen_smolvla \
  outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model

run_smol \
  matched_control_15 \
  outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000015/pretrained_model

run_smol \
  naive_pointwise_kd_15 \
  outputs/train/x_local_kd_screening_v2/naive_pointwise_kd/checkpoints/000015/pretrained_model

run_pi05 \
  pi05_reference \
  outputs/train/pi05_teacher_dense_x_v2/checkpoints/030000/pretrained_model

echo
echo "INDEPENDENT CONFIRMATION V1 ROLLOUTS COMPLETE"
