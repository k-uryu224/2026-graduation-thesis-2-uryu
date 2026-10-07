#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PROTOCOL="configs/evaluation/precision_place_kd_v1_confirmatory.yaml"

OUT_ROOT="results/precision_place_kd_v1/confirmatory_eval"
LOG_ROOT="$OUT_ROOT/logs"

SMOL_PY=".venv-lerobot/bin/python"
PI05_PY=".venv-pi05/bin/python"

FROZEN="outputs/train/smolvla_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"

MATCHED="outputs/train/precision_place_kd_v1/matched_control/checkpoints/000010/pretrained_model"

NAIVE="outputs/train/precision_place_kd_v1/naive_pointwise_kd/checkpoints/000010/pretrained_model"

SELECTIVE="outputs/train/precision_place_kd_v1/selective_pointwise_kd/checkpoints/000010/pretrained_model"

PI05="outputs/train/pi05_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"

for label in \
  frozen \
  matched_control_10 \
  naive_pointwise_kd_10 \
  selective_pointwise_kd_10 \
  pi05_reference
do
  if [ -e "$OUT_ROOT/$label" ]; then
    echo "ERROR: confirmatory output already exists:"
    echo "$OUT_ROOT/$label"
    exit 1
  fi
done

mkdir -p "$LOG_ROOT"

run_smol () {
  label="$1"
  checkpoint="$2"

  echo
  echo "========================================"
  echo "CONFIRMATORY: $label"
  echo "========================================"

  "$SMOL_PY" \
    scripts/evaluate_smolvla_precision_place_v2_no_msaa.py \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$OUT_ROOT/$label" \
    2>&1 \
    | tee "$LOG_ROOT/${label}.log"
}

run_pi05 () {
  label="$1"
  checkpoint="$2"

  echo
  echo "========================================"
  echo "CONFIRMATORY: $label"
  echo "========================================"

  "$PI05_PY" \
    scripts/evaluate_pi05_precision_place_v2_no_msaa.py \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$OUT_ROOT/$label" \
    2>&1 \
    | tee "$LOG_ROOT/${label}.log"
}

run_smol \
  frozen \
  "$FROZEN"

run_smol \
  matched_control_10 \
  "$MATCHED"

run_smol \
  naive_pointwise_kd_10 \
  "$NAIVE"

run_smol \
  selective_pointwise_kd_10 \
  "$SELECTIVE"

run_pi05 \
  pi05_reference \
  "$PI05"

echo
echo "========================================"
echo "ALL CONFIRMATORY EVALUATIONS COMPLETE"
echo "========================================"

for label in \
  frozen \
  matched_control_10 \
  naive_pointwise_kd_10 \
  selective_pointwise_kd_10 \
  pi05_reference
do
  echo
  echo "=== $label ==="

  cat \
    "$OUT_ROOT/$label/position_summary.csv"
done
