#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

PY="$PWD/.venv-lerobot/bin/python"

SCREEN="scripts/screen_smolvla_xy_v1.py"

ROOT_OUT="results/x_local_kd_retention_safe_v2/retention"
OUT_ROOT="$ROOT_OUT/formal"
LOG="$ROOT_OUT/formal_run.log"

VARIATIONS=(
  v05
  v06
  v07
  v08
  v09
)

SEEDS=(
  20261211
  20261212
)

POSITIONS=(
  0.220
  0.230
  0.240
  0.250
  0.260
)

POLICIES=(
  "frozen_base:outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model"
  "matched_005:outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000005/pretrained_model"
  "matched_010:outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000010/pretrained_model"
  "matched_015:outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000015/pretrained_model"
)

mkdir -p "$ROOT_OUT"
mkdir -p "$OUT_ROOT"

exec > >(
  tee -a "$LOG"
) 2>&1

echo "=== RETENTION-SAFE V2 FORMAL SCREEN ==="

for spec in "${POLICIES[@]}"
do
  IFS=: read -r name checkpoint <<< "$spec"

  out="$OUT_ROOT/$name"

  resume_args=()

  if [ -d "$out" ]; then
    echo "RESUME: $out"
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
  "$PY" "$SCREEN" \
    --object-y 0.000 \
    --checkpoint "$checkpoint" \
    --output-dir "$out" \
    --object-xs "${POSITIONS[@]}" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    "${resume_args[@]}"
done

echo
echo "RETENTION-SAFE V2 ROLLOUTS COMPLETE"
