#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

ROOT="$PWD"

EXTRACTOR="scripts/extract_x_action_response_v1.py"
LOCK="configs/evaluation/locks/x_axis_action_response_v1_implementation.sha256"

OUT_ROOT="results/x_axis_action_response_v1/formal"
SMOL_OUT="$OUT_ROOT/smolvla"
PI05_OUT="$OUT_ROOT/pi05"

RESULT_LOCK="results/x_axis_action_response_v1/formal_results.sha256"
STRUCTURAL_SUMMARY="$OUT_ROOT/formal_structural_summary.json"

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

echo "=== X AXIS ACTION RESPONSE FORMAL RUN ==="

echo
echo "=== 1. VERIFY FROZEN IMPLEMENTATION ==="

sha256sum -c "$LOCK" >/dev/null
echo "PASS"

echo
echo "=== 2. PROTECT FORMAL OUTPUT ==="

if [ -e "$OUT_ROOT" ]; then
  echo "REFUSING: formal output already exists:"
  echo "$OUT_ROOT"
  exit 1
fi

if [ -e "$RESULT_LOCK" ]; then
  echo "REFUSING: formal result lock already exists:"
  echo "$RESULT_LOCK"
  exit 1
fi

mkdir -p "$(dirname "$OUT_ROOT")"

echo "PASS"

echo
echo "=== 3. SMOLVLA: 300 INITIAL INFERENCES ==="

MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
PYTHONPATH="$PWD/src" \
.venv-lerobot/bin/python \
  "$EXTRACTOR" \
  --model smolvla \
  --output-dir "$SMOL_OUT" \
  --variation-ids "${VARIATIONS[@]}" \
  --noise-seeds "${SEEDS[@]}"

echo
echo "=== 4. PI05: 300 INITIAL INFERENCES ==="

MUJOCO_GL=egl \
PYOPENGL_PLATFORM=egl \
PYTHONPATH="$PWD/src" \
.venv-pi05/bin/python \
  "$EXTRACTOR" \
  --model pi05 \
  --output-dir "$PI05_OUT" \
  --variation-ids "${VARIATIONS[@]}" \
  --noise-seeds "${SEEDS[@]}"

echo
echo "=== 5. STRUCTURAL VALIDATION ONLY ==="

python3 - <<'PY'
import csv
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(
    "results/x_axis_action_response_v1/formal"
)

SUMMARY = (
    ROOT / "formal_structural_summary.json"
)

MODELS = [
    "smolvla",
    "pi05",
]

POSITIONS = {
    "x_m005": 0.235,
    "nominal": 0.240,
    "x_p005": 0.245,
}

VARIATIONS = [
    f"v{i:02d}"
    for i in range(20)
]

SEEDS = [
    32026091,
    32026092,
    32026093,
    32026094,
    32026095,
]

EXPECTED_CONDITIONS = (
    len(POSITIONS)
    * len(VARIATIONS)
    * len(SEEDS)
)

EXPECTED_ACTION_ROWS = (
    EXPECTED_CONDITIONS
    * 50
    * 6
)


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


manifests = {}

summary = {
    "experiment":
        "x_axis_action_response_v1",
    "stage":
        "formal_structural_validation",
    "action_values_aggregated":
        False,
    "success_rates_inspected":
        False,
    "expected_conditions_per_model":
        EXPECTED_CONDITIONS,
    "expected_action_rows_per_model":
        EXPECTED_ACTION_ROWS,
    "models": {},
}

for model in MODELS:
    root = ROOT / model

    manifest = read_csv(
        root / "condition_manifest.csv"
    )

    raw = read_csv(
        root / "raw_action_chunks.csv"
    )

    metadata = json.loads(
        (
            root / "metadata.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    if len(manifest) != EXPECTED_CONDITIONS:
        raise RuntimeError(
            f"{model}: manifest rows "
            f"{len(manifest)} != "
            f"{EXPECTED_CONDITIONS}"
        )

    if len(raw) != EXPECTED_ACTION_ROWS:
        raise RuntimeError(
            f"{model}: action rows "
            f"{len(raw)} != "
            f"{EXPECTED_ACTION_ROWS}"
        )

    if metadata[
        "physics_steps_executed"
    ] != 0:
        raise RuntimeError(
            f"{model}: physics steps != 0"
        )

    if metadata[
        "conditions"
    ] != EXPECTED_CONDITIONS:
        raise RuntimeError(
            f"{model}: metadata condition mismatch"
        )

    if metadata[
        "raw_action_rows"
    ] != EXPECTED_ACTION_ROWS:
        raise RuntimeError(
            f"{model}: metadata action mismatch"
        )

    keys = {
        (
            row["position_id"],
            row["variation_id"],
            int(row["noise_seed"]),
        )
        for row in manifest
    }

    expected_keys = {
        (
            position,
            variation,
            seed,
        )
        for position in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
    }

    if keys != expected_keys:
        missing = expected_keys - keys
        extra = keys - expected_keys

        raise RuntimeError(
            f"{model}: condition-key mismatch "
            f"missing={len(missing)} "
            f"extra={len(extra)}"
        )

    counts = {}

    for row in raw:
        key = (
            row["position_id"],
            row["variation_id"],
            int(row["noise_seed"]),
        )

        counts[key] = (
            counts.get(
                key,
                0,
            )
            + 1
        )

        for column in [
            "postprocessed_action",
            "clipped_action",
        ]:
            value = float(
                row[column]
            )

            if not math.isfinite(
                value
            ):
                raise RuntimeError(
                    f"{model}: non-finite action"
                )

    if set(
        counts.values()
    ) != {300}:
        raise RuntimeError(
            f"{model}: not exactly 50x6 "
            "rows per condition"
        )

    max_state_diff = 0.0

    for variation in VARIATIONS:
        for seed in SEEDS:
            rows = [
                row
                for row in manifest
                if (
                    row["variation_id"]
                    == variation
                    and int(
                        row["noise_seed"]
                    )
                    == seed
                )
            ]

            if len(rows) != 3:
                raise RuntimeError(
                    f"{model}: missing position "
                    f"{variation=} {seed=}"
                )

            by_position = {
                row["position_id"]:
                    np.asarray(
                        [
                            float(
                                row[
                                    f"initial_state_{i}"
                                ]
                            )
                            for i in range(6)
                        ],
                        dtype=np.float64,
                    )
                for row in rows
            }

            ref = by_position[
                "nominal"
            ]

            for state in (
                by_position.values()
            ):
                diff = float(
                    np.max(
                        np.abs(
                            state - ref
                        )
                    )
                )

                max_state_diff = max(
                    max_state_diff,
                    diff,
                )

    if max_state_diff > 1e-12:
        raise RuntimeError(
            f"{model}: initial state changed "
            f"across x: {max_state_diff:.3e}"
        )

    for seed in SEEDS:
        hashes = {
            row["noise_sha256"]
            for row in manifest
            if int(
                row["noise_seed"]
            ) == seed
        }

        if len(hashes) != 1:
            raise RuntimeError(
                f"{model}: seed {seed} produced "
                f"{len(hashes)} numeric first-noise "
                "tensors"
            )

    manifests[
        model
    ] = manifest

    summary[
        "models"
    ][model] = {
        "conditions":
            len(manifest),
        "action_rows":
            len(raw),
        "chunk_shape":
            [50, 6],
        "physics_steps_executed":
            0,
        "max_initial_state_diff_across_x":
            max_state_diff,
        "unique_first_noise_tensor_per_seed":
            True,
    }

    print(
        f"{model:8s}: "
        f"conditions={len(manifest)} "
        f"action_rows={len(raw)} "
        "physics_steps=0 "
        f"max_x_state_diff="
        f"{max_state_diff:.3e}"
    )


def state_map(rows):
    output = {}

    for row in rows:
        key = (
            row["position_id"],
            row["variation_id"],
            int(row["noise_seed"]),
        )

        output[key] = np.asarray(
            [
                float(
                    row[
                        f"initial_state_{i}"
                    ]
                )
                for i in range(6)
            ],
            dtype=np.float64,
        )

    return output


smol_states = state_map(
    manifests["smolvla"]
)

pi_states = state_map(
    manifests["pi05"]
)

if (
    smol_states.keys()
    != pi_states.keys()
):
    raise RuntimeError(
        "Cross-model condition keys differ."
    )

cross_model_max = 0.0

for key in smol_states:
    diff = float(
        np.max(
            np.abs(
                smol_states[key]
                - pi_states[key]
            )
        )
    )

    cross_model_max = max(
        cross_model_max,
        diff,
    )

if cross_model_max > 1e-12:
    raise RuntimeError(
        "Cross-model initial-state mismatch: "
        f"{cross_model_max:.3e}"
    )

summary[
    "cross_model_max_initial_state_diff"
] = cross_model_max

SUMMARY.write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
)

print(
    "cross-model max initial-state diff:",
    f"{cross_model_max:.3e}",
)

print()
print(
    "TOTAL INITIAL INFERENCES:",
    EXPECTED_CONDITIONS * 2,
)

print(
    "TOTAL ACTION VALUES:",
    EXPECTED_ACTION_ROWS * 2,
)

print(
    "PASS: formal structure complete."
)

print(
    "NOTE: action responses have not been "
    "aggregated or interpreted."
)
PY

echo
echo "=== 6. CREATE FORMAL RESULT HASH LOCK ==="

find "$OUT_ROOT" \
  -type f \
  \( \
    -name '*.csv' \
    -o -name '*.json' \
    -o -name '*.log' \
  \) \
  -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > "$RESULT_LOCK"

sha256sum -c "$RESULT_LOCK" >/dev/null

echo "PASS: formal result hashes created."

echo
echo "=== IMPORTANT ==="
echo "Do not inspect Action Response values yet."
echo "Freeze the analysis implementation first."

echo
echo "X AXIS ACTION RESPONSE FORMAL EXTRACTION COMPLETED"
