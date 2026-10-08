#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SCRIPT="$ROOT/scripts/diagnose_precision_place_phase_response_confirmation_split_v1.py"
OUT="$ROOT/results/precision_place_phase_response_confirmation_v1_split"

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONUNBUFFERED=1
export PYTHONPATH="$ROOT/scripts:$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

echo "=== STAGE A: EXPORT INPUTS ==="

"$ROOT/.venv-lerobot/bin/python" \
  "$SCRIPT" \
  export-inputs \
  --output-dir "$OUT"

echo
echo "=== STAGE B: STUDENT ==="

"$ROOT/.venv-lerobot/bin/python" \
  "$SCRIPT" \
  infer \
  --model student \
  --output-dir "$OUT"

echo
echo "=== STAGE C: TEACHER ==="

"$ROOT/.venv-pi05/bin/python" \
  "$SCRIPT" \
  infer \
  --model teacher \
  --output-dir "$OUT"

echo
echo "=== STAGE D: AGGREGATE ==="

"$ROOT/.venv-lerobot/bin/python" \
  "$SCRIPT" \
  aggregate \
  --output-dir "$OUT"

echo
echo "SPLIT FORMAL CONFIRMATION: COMPLETE"
