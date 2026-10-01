#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

SMOL_PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCREEN="scripts/screen_smolvla_xy_v1.py"
PI05_SCREEN="scripts/screen_pi05_xy_v1.py"

ROOT="results/x_local_kd_screening_v2/local_screening"
FORMAL="$ROOT/formal"
LOG="$ROOT/formal_run.log"

POSITIONS=(
  0.235
  0.240
  0.245
)

VARIATIONS=(
  v10
  v11
  v12
  v13
  v14
  v15
  v16
  v17
  v18
  v19
)

SEEDS=(
  20261121
  20261122
  20261123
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
    echo "RESUME $name"
    resume_args+=(--resume)
  fi

  echo
  echo "========================================"
  echo "policy=$name"
  echo "checkpoint=$checkpoint"
  echo "========================================"

  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/src" \
  "$SMOL_PY" "$SMOL_SCREEN" \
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
    echo "RESUME $name"
    resume_args+=(--resume)
  fi

  echo
  echo "========================================"
  echo "policy=$name"
  echo "checkpoint=$checkpoint"
  echo "========================================"

  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/src" \
  "$PI05_PY" "$PI05_SCREEN" \
    --object-y 0.000 \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    "${resume_args[@]}"
}


echo "=== X-LOCAL KD SCREENING V2 ==="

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
echo "X-LOCAL KD SCREENING V2 ROLLOUTS COMPLETE"
