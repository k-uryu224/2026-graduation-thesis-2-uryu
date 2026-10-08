#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LOCK="configs/evaluation/locks/precision_place_phase_response_kd_v1_training_implementation.sha256"

TRAINER="scripts/train_smolvla_precision_place_phase_response_kd_v1.py"

echo "=== VERIFY FROZEN TRAINER ==="
sha256sum -c "$LOCK"

conditions=(
  phase_response_lambda025
  phase_response_lambda050
  phase_response_lambda100
)

for condition in "${conditions[@]}"; do
  OUT="outputs/train/precision_place_phase_response_kd_v1/$condition"
  RES="results/precision_place_phase_response_kd_v1/${condition}_training"

  echo
  echo "============================================================"
  echo "TRAIN: $condition"
  echo "============================================================"

  if [ -e "$OUT" ] || [ -e "$RES" ]; then
    echo "ERROR: output already exists for $condition"
    exit 1
  fi

  "$ROOT/.venv-lerobot/bin/python" \
    "$TRAINER" \
    --condition "$condition" \
    --output-root "$OUT" \
    --results-dir "$RES"

  echo
  echo "$condition: TRAINING PASS"
done

echo
echo "============================================================"
echo "ALL PHASE-RESPONSE CANDIDATE TRAINING COMPLETE"
echo "============================================================"
