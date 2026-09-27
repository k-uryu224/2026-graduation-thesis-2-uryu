#!/usr/bin/env bash
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

LOCK="configs/evaluation/locks/local_xy_variation_sensitivity_v1_implementation.sha256"

OUT_ROOT="results/local_xy_variation_sensitivity_v1/formal"
HASH_FILE="results/local_xy_variation_sensitivity_v1/formal_results.sha256"
LOG="results/local_xy_variation_sensitivity_v1/formal_run.log"

SMOL_PY="$PWD/.venv-lerobot/bin/python"
PI05_PY="$PWD/.venv-pi05/bin/python"

SMOL_SCRIPT="scripts/screen_smolvla_xy_v1.py"
PI05_SCRIPT="scripts/screen_pi05_xy_v1.py"

SMOL_CKPT="outputs/train/smolvla_baseline_dense_x_v2/checkpoints/030000/pretrained_model"
PI05_CKPT="outputs/train/pi05_teacher_dense_x_v2/checkpoints/030000/pretrained_model"

VARIATIONS=(
  v00 v01 v02 v03 v04
  v05 v06 v07 v08 v09
  v10 v11 v12 v13 v14
  v15 v16 v17 v18 v19
)

SEEDS=(
  32026091
  32026092
  32026093
  32026094
  32026095
)

POSITIONS=(
  "x_m005:0.235:0.000"
  "x_p005:0.245:0.000"
  "nominal:0.240:0.000"
  "y_m005:0.240:-0.005"
  "y_p005:0.240:0.005"
)

echo "=== VERIFY FROZEN IMPLEMENTATION ==="
sha256sum -c "$LOCK" >/dev/null
echo "PASS"

if [ -f "$HASH_FILE" ]; then
  echo
  echo "Formal result lock already exists."
  sha256sum -c "$HASH_FILE"
  echo "FORMAL RUN ALREADY COMPLETE"
  exit 0
fi

mkdir -p "$OUT_ROOT"

exec > >(tee -a "$LOG") 2>&1

run_condition() {
  local model="$1"
  local py="$2"
  local script="$3"
  local ckpt="$4"
  local tag="$5"
  local x="$6"
  local y="$7"

  local out="$OUT_ROOT/$model/$tag"

  local resume_args=()

  if [ -d "$out" ]; then
    echo "RESUME: $out"
    resume_args+=(--resume)
  fi

  echo
  echo "========================================"
  echo "model=$model"
  echo "position=$tag"
  echo "x=$x y=$y"
  echo "========================================"

  MUJOCO_GL=egl \
  PYOPENGL_PLATFORM=egl \
  PYTHONPATH="$PWD/src" \
  "$py" "$script" \
    --object-y "$y" \
    --checkpoint "$ckpt" \
    --output-dir "$out" \
    --object-xs "$x" \
    --variation-ids "${VARIATIONS[@]}" \
    --noise-seeds "${SEEDS[@]}" \
    --frames 210 \
    "${resume_args[@]}"
}

echo
echo "=== SMOLVLA: 500 ROLLOUTS ==="

for spec in "${POSITIONS[@]}"; do
  IFS=: read -r tag x y <<< "$spec"

  run_condition \
    smolvla \
    "$SMOL_PY" \
    "$SMOL_SCRIPT" \
    "$SMOL_CKPT" \
    "$tag" "$x" "$y"
done

echo
echo "=== PI05: 500 ROLLOUTS ==="

for spec in "${POSITIONS[@]}"; do
  IFS=: read -r tag x y <<< "$spec"

  run_condition \
    pi05 \
    "$PI05_PY" \
    "$PI05_SCRIPT" \
    "$PI05_CKPT" \
    "$tag" "$x" "$y"
done

echo
echo "=== STRUCTURAL VALIDATION ==="

"$SMOL_PY" - <<'PY'
import csv
from pathlib import Path

root = Path(
    "results/local_xy_variation_sensitivity_v1/formal"
)

positions = {
    "x_m005": (0.235, 0.000),
    "x_p005": (0.245, 0.000),
    "nominal": (0.240, 0.000),
    "y_m005": (0.240, -0.005),
    "y_p005": (0.240, 0.005),
}

models = [
    "smolvla",
    "pi05",
]

expected_seeds = {
    32026091,
    32026092,
    32026093,
    32026094,
    32026095,
}

expected_variations = {
    f"v{i:02d}"
    for i in range(20)
}

state_cols = [
    f"initial_state_{i}"
    for i in range(6)
]

data = {}

for model in models:
    for pos, (expected_x, expected_y) in positions.items():
        path = root / model / pos / "trial_summary.csv"

        with path.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows = list(csv.DictReader(f))

        if len(rows) != 100:
            raise RuntimeError(
                f"{model}/{pos}: expected 100 rows, got {len(rows)}"
            )

        keys = set()

        for row in rows:
            seed = int(row["noise_seed"])
            variation = row["variation_id"]

            if seed not in expected_seeds:
                raise RuntimeError(
                    f"{model}/{pos}: unexpected seed={seed}"
                )

            if variation not in expected_variations:
                raise RuntimeError(
                    f"{model}/{pos}: unexpected variation={variation}"
                )

            x = float(row["object_x_m"])
            y = float(row["object_y_m"])

            if abs(x - expected_x) > 1e-12:
                raise RuntimeError(
                    f"{model}/{pos}: x mismatch"
                )

            if abs(y - expected_y) > 1e-12:
                raise RuntimeError(
                    f"{model}/{pos}: y mismatch"
                )

            key = (seed, variation)

            if key in keys:
                raise RuntimeError(
                    f"{model}/{pos}: duplicate key {key}"
                )

            keys.add(key)

            state = tuple(
                float(row[c])
                for c in state_cols
            )

            data[(model, pos, key)] = state

        if len(keys) != 100:
            raise RuntimeError(
                f"{model}/{pos}: expected 100 unique keys"
            )

        print(
            f"{model:7s} {pos:8s}: "
            f"rows=100 keys=100"
        )

max_initial_diff = 0.0

for seed in expected_seeds:
    for variation in expected_variations:
        key = (seed, variation)

        reference = data[
            ("smolvla", "nominal", key)
        ]

        for model in models:
            for pos in positions:
                state = data[
                    (model, pos, key)
                ]

                diff = max(
                    abs(a - b)
                    for a, b in zip(
                        reference,
                        state,
                    )
                )

                max_initial_diff = max(
                    max_initial_diff,
                    diff,
                )

                if diff > 1e-12:
                    raise RuntimeError(
                        "Initial-state mismatch: "
                        f"{model}/{pos}/{key}: {diff}"
                    )

print(
    "max_initial_state_diff_across_all_pairs=",
    f"{max_initial_diff:.3e}",
)

print(
    "PASS: 1000 rollouts structurally complete "
    "with identical paired initial states."
)
PY

echo
echo "=== HASH FORMAL CSV / JSON RESULTS ==="

find "$OUT_ROOT" \
  -type f \
  \( -name '*.csv' -o -name '*.json' \) \
  -exec sha256sum {} + \
  | sort \
  > "$HASH_FILE"

sha256sum -c "$HASH_FILE" >/dev/null

echo "PASS: formal result hashes created."

echo
echo "=== IMPORTANT ==="
echo "Do not inspect success rates yet."
echo "Freeze the analysis implementation first."

echo
echo "LOCAL XY FORMAL ROLLOUTS COMPLETED"
