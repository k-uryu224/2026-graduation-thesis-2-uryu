#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

VALIDATE_ONLY=0

if [[ "${1:-}" == "--validate-only" ]]; then
  VALIDATE_ONLY=1
  shift
fi

if [[ "$#" -ne 0 ]]; then
  echo "usage: $0 [--validate-only]"
  exit 2
fi

# Headless MuJoCo + repo package visibility.
unset DISPLAY
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCREEN="scripts/screen_smolvla_xy_capability_map_v1.py"
PI05_SCREEN="scripts/screen_pi05_xy_capability_map_v1.py"

PROTOCOL="configs/evaluation/x_local_kd_selective_retention_v2_independent_evaluation_protocol.json"
PROTOCOL_LOCK="configs/evaluation/locks/x_local_kd_selective_retention_v2_independent_evaluation_protocol.sha256"

FIXTURE="configs/trajectory/grasp_variations_x_local_kd_selective_retention_v2_independent_eval.json"
VARIATION_LOCK="configs/evaluation/locks/x_local_kd_selective_retention_v2_independent_variations.sha256"

TRAINING_RESULT_LOCK="configs/training/x_local_kd_selective_retention_v2_training_results.sha256"
CHECKPOINT_HASHES="results/x_local_kd_selective_retention_v2/training/checkpoint_files.sha256"

ROOT="results/x_local_kd_selective_retention_v2/independent_evaluation"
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
  ret00
  ret01
  ret02
  ret03
  ret04
  ret05
  ret06
  ret07
  ret08
  ret09
)

SEEDS=(
  20270321
  20270322
  20270323
)

FROZEN_CKPT="outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model"
MATCHED_CKPT="outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000015/pretrained_model"
NAIVE_CKPT="outputs/train/x_local_kd_screening_v2/naive_pointwise_kd/checkpoints/000015/pretrained_model"
SELECTIVE_V1_CKPT="outputs/train/x_local_kd_selective_v1/selective_kd/checkpoints/000015/pretrained_model"
SELECTIVE_V2_CKPT="outputs/train/x_local_kd_selective_retention_v2/selective_retention/checkpoints/000015/pretrained_model"
PI05_CKPT="outputs/train/pi05_teacher_dense_x_v2/checkpoints/030000/pretrained_model"


echo "=== PRE-FLIGHT HASH VERIFICATION ==="

sha256sum -c "$PROTOCOL_LOCK" >/dev/null
sha256sum -c "$VARIATION_LOCK" >/dev/null
sha256sum -c "$TRAINING_RESULT_LOCK" >/dev/null
sha256sum -c "$CHECKPOINT_HASHES" >/dev/null

echo "hashes: PASS"


for path in \
  "$PY" \
  "$PI05_PY" \
  "$SMOL_SCREEN" \
  "$PI05_SCREEN" \
  "$PROTOCOL" \
  "$FIXTURE"
do
  test -e "$path" || {
    echo "ERROR: missing path: $path"
    exit 1
  }
done


for ckpt in \
  "$FROZEN_CKPT" \
  "$MATCHED_CKPT" \
  "$NAIVE_CKPT" \
  "$SELECTIVE_V1_CKPT" \
  "$SELECTIVE_V2_CKPT" \
  "$PI05_CKPT"
do
  test -d "$ckpt" || {
    echo "ERROR: missing checkpoint: $ckpt"
    exit 1
  }
done


python3 - <<'PY'
import json
from pathlib import Path

protocol = json.loads(
    Path(
        "configs/evaluation/"
        "x_local_kd_selective_retention_v2_independent_evaluation_protocol.json"
    ).read_text()
)

fixture = json.loads(
    Path(
        "configs/trajectory/"
        "grasp_variations_x_local_kd_selective_retention_v2_independent_eval.json"
    ).read_text()
)

assert protocol["positions_m"] == [
    0.220, 0.225, 0.230,
    0.235, 0.240, 0.245,
    0.250, 0.255, 0.260,
]

assert protocol["policy_noise_seeds"] == [
    20270321,
    20270322,
    20270323,
]

assert protocol["frames_per_trial"] == 210
assert protocol["trials_per_policy"] == 270
assert protocol["policy_count"] == 6
assert protocol["total_formal_rollouts"] == 1620

assert [
    x["id"]
    for x in fixture["variations"]
] == [
    f"ret{i:02d}"
    for i in range(10)
]

expected = {
    "frozen_smolvla":
        "outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model",
    "matched_control_15":
        "outputs/train/x_local_kd_retention_safe_v2/matched_control/checkpoints/000015/pretrained_model",
    "naive_pointwise_kd_15":
        "outputs/train/x_local_kd_screening_v2/naive_pointwise_kd/checkpoints/000015/pretrained_model",
    "selective_kd_15":
        "outputs/train/x_local_kd_selective_v1/selective_kd/checkpoints/000015/pretrained_model",
    "selective_retention_v2_15":
        "outputs/train/x_local_kd_selective_retention_v2/selective_retention/checkpoints/000015/pretrained_model",
    "pi05_reference":
        "outputs/train/pi05_teacher_dense_x_v2/checkpoints/030000/pretrained_model",
}

actual = {
    k: v["checkpoint"]
    for k, v
    in protocol["policies"].items()
}

assert actual == expected

print("protocol/fixture/checkpoints: PASS")
PY


echo "environment:"
echo "  DISPLAY=${DISPLAY-<unset>}"
echo "  MUJOCO_GL=$MUJOCO_GL"
echo "  PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM"

if [[ "$VALIDATE_ONLY" -eq 1 ]]; then
  echo
  echo "SELECTIVE + RETENTION V2 RUNNER VALIDATION PASSED"
  exit 0
fi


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

  if [[ "$done" -gt 270 ]]; then
    echo "ERROR: $name has too many rows: $done"
    exit 1
  fi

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

  if [[ "$done" -gt 270 ]]; then
    echo "ERROR: $name has too many rows: $done"
    exit 1
  fi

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


echo "=== SELECTIVE + RETENTION V2 INDEPENDENT EVALUATION ==="
echo "positions=${POSITIONS[*]}"
echo "variations=ret00-ret09"
echo "seeds=${SEEDS[*]}"
echo "trials/policy=270"
echo "policies=6"
echo "total=1620"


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
  "$SELECTIVE_V1_CKPT"

run_smol \
  selective_retention_v2_15 \
  "$SELECTIVE_V2_CKPT"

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
  selective_retention_v2_15 \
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

if [[ "$total" -ne 1620 ]]; then
  echo "ERROR: expected 1620, got $total"
  exit 1
fi

echo
echo "TOTAL: 1620/1620"
echo "SELECTIVE + RETENTION V2 INDEPENDENT EVALUATION ROLLOUTS COMPLETE"
