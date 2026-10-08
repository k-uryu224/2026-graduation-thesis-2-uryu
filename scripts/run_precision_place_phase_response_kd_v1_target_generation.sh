#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SCRIPT="$ROOT/scripts/generate_precision_place_phase_response_kd_v1_targets_split.py"

PROTOCOL="$ROOT/configs/evaluation/precision_place_phase_response_kd_v1_targets.yaml"

OUT="$ROOT/results/precision_place_phase_response_kd_v1/targets_raw"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/scripts:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== STAGE A: EXPORT FRESH T3 SOURCE STATES ==="

"$ROOT/.venv-lerobot/bin/python" \
  "$SCRIPT" \
  export-inputs \
  --protocol "$PROTOCOL" \
  --output-dir "$OUT"

echo
echo "=== STAGE B: PI05 TEACHER TARGETS ==="

"$ROOT/.venv-pi05/bin/python" \
  "$SCRIPT" \
  infer \
  --protocol "$PROTOCOL" \
  --model teacher \
  --output-dir "$OUT"

echo
echo "PHASE RESPONSE KD V1 RAW TARGET GENERATION: COMPLETE"
