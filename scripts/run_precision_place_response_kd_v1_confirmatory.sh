#!/usr/bin/env bash
set -euo pipefail

ROOT="$(
  cd "$(
    dirname "${BASH_SOURCE[0]}"
  )/.."
  pwd
)"

cd "$ROOT"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export PYTHONPATH="$ROOT/src:$ROOT/scripts${PYTHONPATH:+:$PYTHONPATH}"

PROTOCOL="configs/evaluation/precision_place_response_kd_v1_confirmatory.yaml"

OUT_ROOT="results/precision_place_response_kd_v1/confirmatory"

FROZEN="outputs/train/smolvla_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"

MATCHED="outputs/train/precision_place_response_kd_v1/local_matched_control/checkpoints/000010/pretrained_model"

POINTWISE="outputs/train/precision_place_response_kd_v1/local_pointwise_kd/checkpoints/000010/pretrained_model"

RESPONSE="outputs/train/precision_place_response_kd_v1/local_response_kd/checkpoints/000010/pretrained_model"

PI05="outputs/train/pi05_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"

for path in \
  "$PROTOCOL" \
  "$FROZEN" \
  "$MATCHED" \
  "$POINTWISE" \
  "$RESPONSE" \
  "$PI05"
do
  if [ ! -e "$path" ]; then
    echo "Missing required path: $path"
    exit 1
  fi
done

if [ -e "$OUT_ROOT" ]; then
  echo "Refusing to overwrite existing output:"
  echo "  $OUT_ROOT"
  exit 1
fi

mkdir -p "$OUT_ROOT"

run_smol() {
  local label="$1"
  local checkpoint="$2"

  echo
  echo "============================================================"
  echo "$label"
  echo "============================================================"

  "$ROOT/.venv-lerobot/bin/python" \
    scripts/evaluate_smolvla_precision_place_v2_no_msaa.py \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$OUT_ROOT/$label"
}

run_pi05() {
  local label="$1"
  local checkpoint="$2"

  echo
  echo "============================================================"
  echo "$label"
  echo "============================================================"

  "$ROOT/.venv-pi05/bin/python" \
    scripts/evaluate_pi05_precision_place_v2_no_msaa.py \
    --protocol "$PROTOCOL" \
    --checkpoint "$checkpoint" \
    --output-dir "$OUT_ROOT/$label"
}

# Fixed execution order before observing any d00-d19 outcome.
run_smol \
  "frozen" \
  "$FROZEN"

run_smol \
  "local_matched_control_10" \
  "$MATCHED"

run_smol \
  "local_pointwise_kd_10" \
  "$POINTWISE"

run_smol \
  "local_response_kd_10" \
  "$RESPONSE"

run_pi05 \
  "pi05_reference" \
  "$PI05"

echo
echo "ALL RESPONSE-KD CONFIRMATORY EVALUATIONS COMPLETE"
