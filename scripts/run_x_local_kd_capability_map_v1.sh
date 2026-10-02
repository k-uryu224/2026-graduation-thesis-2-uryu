#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SMOL_PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCREEN="scripts/screen_smolvla_xy_capability_map_v1.py"
PI05_SCREEN="scripts/screen_pi05_xy_capability_map_v1.py"

FIXTURE="configs/trajectory/grasp_variations_x_local_kd_capability_map_v1.json"

ROOT="results/x_local_kd_capability_map_v1"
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
  cm00
  cm01
  cm02
  cm03
  cm04
  cm05
  cm06
  cm07
  cm08
  cm09
)

SEEDS=(
  20270121
  20270122
  20270123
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


echo "=== CAPABILITY MAP V1 ==="
echo "variations=cm00-cm09"
echo "seeds=20270121-20270123"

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
echo "CAPABILITY MAP V1 ROLLOUTS COMPLETE"
