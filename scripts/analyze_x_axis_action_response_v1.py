#!/usr/bin/env python3

import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

MODELS = [
    "smolvla",
    "pi05",
]

POSITIONS = {
    "x_m005": {
        "x": 0.235,
        "delta_x": -0.005,
    },
    "nominal": {
        "x": 0.240,
        "delta_x": 0.0,
    },
    "x_p005": {
        "x": 0.245,
        "delta_x": 0.005,
    },
}

SIDES = [
    "x_m005",
    "x_p005",
]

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

ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

STEPS = list(
    range(50)
)

SIGN_ZERO_TOLERANCE = 1e-6

SUCCESS_GROUPS = [
    "both_success",
    "smolvla_only",
    "pi05_only",
    "both_fail",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--formal-root",
        type=Path,
        default=(
            ROOT
            / "results/x_axis_action_response_v1/formal"
        ),
    )

    parser.add_argument(
        "--local-xy-root",
        type=Path,
        default=(
            ROOT
            / "results/local_xy_variation_sensitivity_v1/formal"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            ROOT
            / "results/x_axis_action_response_v1/analysis"
        ),
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    return parser.parse_args()


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def ensure_finite(value, label):
    value = float(value)

    if not math.isfinite(
        value
    ):
        raise RuntimeError(
            f"Non-finite {label}: {value}"
        )

    return value


def response_sign(value):
    value = float(value)

    if value > SIGN_ZERO_TOLERANCE:
        return 1

    if value < -SIGN_ZERO_TOLERANCE:
        return -1

    return 0


def mean_or_nan(values):
    if not values:
        return float("nan")

    return float(
        np.mean(
            np.asarray(
                values,
                dtype=np.float64,
            )
        )
    )


def std_or_nan(values):
    if len(values) < 2:
        return float("nan")

    return float(
        np.std(
            np.asarray(
                values,
                dtype=np.float64,
            ),
            ddof=1,
        )
    )


def validate_formal_inputs(
    formal_root,
):
    manifests = {}
    actions = {}

    expected_condition_keys = {
        (
            position,
            variation,
            seed,
        )
        for position in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
    }

    expected_action_keys = {
        (
            position,
            variation,
            seed,
            step,
            action_name,
        )
        for position in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
        for step in STEPS
        for action_name in ACTION_NAMES
    }

    for model in MODELS:
        model_root = (
            formal_root
            / model
        )

        manifest_path = (
            model_root
            / "condition_manifest.csv"
        )

        action_path = (
            model_root
            / "raw_action_chunks.csv"
        )

        metadata_path = (
            model_root
            / "metadata.json"
        )

        for path in [
            manifest_path,
            action_path,
            metadata_path,
        ]:
            if not path.is_file():
                raise RuntimeError(
                    f"Missing formal input: {path}"
                )

        manifest_rows = read_csv(
            manifest_path
        )

        action_rows = read_csv(
            action_path
        )

        metadata = json.loads(
            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        if len(
            manifest_rows
        ) != 300:
            raise RuntimeError(
                f"{model}: expected 300 manifest rows, "
                f"got {len(manifest_rows)}"
            )

        if len(
            action_rows
        ) != 90000:
            raise RuntimeError(
                f"{model}: expected 90000 action rows, "
                f"got {len(action_rows)}"
            )

        if metadata.get(
            "physics_steps_executed"
        ) != 0:
            raise RuntimeError(
                f"{model}: physics steps != 0"
            )

        manifest_map = {}

        for row in manifest_rows:
            key = (
                row["position_id"],
                row["variation_id"],
                int(
                    row["noise_seed"]
                ),
            )

            if key in manifest_map:
                raise RuntimeError(
                    f"{model}: duplicate manifest key {key}"
                )

            if key not in expected_condition_keys:
                raise RuntimeError(
                    f"{model}: unexpected condition key {key}"
                )

            position = row[
                "position_id"
            ]

            expected_x = (
                POSITIONS[
                    position
                ][
                    "x"
                ]
            )

            if not math.isclose(
                float(
                    row["object_x_m"]
                ),
                expected_x,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"{model}: object x mismatch {key}"
                )

            if not math.isclose(
                float(
                    row["object_y_m"]
                ),
                0.0,
                abs_tol=1e-12,
            ):
                raise RuntimeError(
                    f"{model}: object y mismatch {key}"
                )

            state = np.asarray(
                [
                    ensure_finite(
                        row[
                            f"initial_state_{i}"
                        ],
                        "initial state",
                    )
                    for i in range(6)
                ],
                dtype=np.float64,
            )

            manifest_map[
                key
            ] = {
                "state":
                    state,
                "noise_sha256":
                    row[
                        "noise_sha256"
                    ],
            }

        if (
            set(
                manifest_map
            )
            != expected_condition_keys
        ):
            raise RuntimeError(
                f"{model}: incomplete manifest keys"
            )

        max_x_state_diff = 0.0

        for variation in VARIATIONS:
            for seed in SEEDS:
                reference = (
                    manifest_map[
                        (
                            "nominal",
                            variation,
                            seed,
                        )
                    ][
                        "state"
                    ]
                )

                for position in POSITIONS:
                    candidate = (
                        manifest_map[
                            (
                                position,
                                variation,
                                seed,
                            )
                        ][
                            "state"
                        ]
                    )

                    diff = float(
                        np.max(
                            np.abs(
                                candidate
                                - reference
                            )
                        )
                    )

                    max_x_state_diff = max(
                        max_x_state_diff,
                        diff,
                    )

        if max_x_state_diff > 1e-12:
            raise RuntimeError(
                f"{model}: robot state differs across x: "
                f"{max_x_state_diff:.3e}"
            )

        for seed in SEEDS:
            hashes = {
                item[
                    "noise_sha256"
                ]
                for key, item
                in manifest_map.items()
                if key[2] == seed
            }

            if len(hashes) != 1:
                raise RuntimeError(
                    f"{model}: first-noise mismatch "
                    f"for seed={seed}"
                )

        action_map = {}

        for row in action_rows:
            key = (
                row["position_id"],
                row["variation_id"],
                int(
                    row["noise_seed"]
                ),
                int(
                    row["action_step"]
                ),
                row["action_name"],
            )

            if key in action_map:
                raise RuntimeError(
                    f"{model}: duplicate action key {key}"
                )

            if key not in expected_action_keys:
                raise RuntimeError(
                    f"{model}: unexpected action key {key}"
                )

            post = ensure_finite(
                row[
                    "postprocessed_action"
                ],
                "postprocessed action",
            )

            clipped = ensure_finite(
                row[
                    "clipped_action"
                ],
                "clipped action",
            )

            action_map[
                key
            ] = {
                "postprocessed":
                    post,
                "clipped":
                    clipped,
            }

        if (
            set(
                action_map
            )
            != expected_action_keys
        ):
            raise RuntimeError(
                f"{model}: incomplete action keys"
            )

        manifests[
            model
        ] = manifest_map

        actions[
            model
        ] = action_map

        print(
            f"{model:8s}: "
            "conditions=300 "
            "action_rows=90000 "
            "physics_steps=0 "
            f"max_x_state_diff="
            f"{max_x_state_diff:.3e}"
        )

    cross_model_max = 0.0

    for key in expected_condition_keys:
        diff = float(
            np.max(
                np.abs(
                    manifests[
                        "smolvla"
                    ][
                        key
                    ][
                        "state"
                    ]
                    - manifests[
                        "pi05"
                    ][
                        key
                    ][
                        "state"
                    ]
                )
            )
        )

        cross_model_max = max(
            cross_model_max,
            diff,
        )

    if cross_model_max > 1e-12:
        raise RuntimeError(
            "Cross-model robot initial-state "
            f"mismatch: {cross_model_max:.3e}"
        )

    print(
        "cross-model max initial-state diff:",
        f"{cross_model_max:.3e}",
    )

    return (
        manifests,
        actions,
        cross_model_max,
    )


def validate_success_inputs(
    local_xy_root,
):
    success = {}

    expected_pairs = {
        (
            variation,
            seed,
        )
        for variation in VARIATIONS
        for seed in SEEDS
    }

    for model in MODELS:
        for position in SIDES:
            path = (
                local_xy_root
                / model
                / position
                / "trial_summary.csv"
            )

            if not path.is_file():
                raise RuntimeError(
                    f"Missing Local XY success input: {path}"
                )

            rows = read_csv(
                path
            )

            if len(rows) != 100:
                raise RuntimeError(
                    f"{model}/{position}: "
                    f"expected 100 success rows, "
                    f"got {len(rows)}"
                )

            pair_map = {}

            for row in rows:
                key = (
                    row[
                        "variation_id"
                    ],
                    int(
                        row[
                            "noise_seed"
                        ]
                    ),
                )

                if key in pair_map:
                    raise RuntimeError(
                        f"Duplicate success key: "
                        f"{model}/{position}/{key}"
                    )

                if key not in expected_pairs:
                    raise RuntimeError(
                        f"Unexpected success key: {key}"
                    )

                value = int(
                    row[
                        "success"
                    ]
                )

                if value not in (
                    0,
                    1,
                ):
                    raise RuntimeError(
                        f"Non-binary success: {value}"
                    )

                pair_map[
                    key
                ] = value

            if (
                set(
                    pair_map
                )
                != expected_pairs
            ):
                raise RuntimeError(
                    f"Incomplete success pairs: "
                    f"{model}/{position}"
                )

            success[
                (
                    model,
                    position,
                )
            ] = pair_map

            print(
                f"Local XY {model:8s} "
                f"{position:8s}: "
                "success_rows=100"
            )

    return success


def write_csv(
    path,
    fieldnames,
    rows,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def success_group(
    smol,
    pi05,
):
    if smol and pi05:
        return "both_success"

    if smol and not pi05:
        return "smolvla_only"

    if pi05 and not smol:
        return "pi05_only"

    return "both_fail"


def analyze(
    *,
    formal_root,
    output_dir,
    actions,
    success,
):
    if output_dir.exists():
        raise RuntimeError(
            f"Analysis output already exists: "
            f"{output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    #
    # 1. Merge frozen raw action chunks.
    #
    merged_raw_rows = []

    raw_fields = [
        "model",
        "position_id",
        "object_x_m",
        "object_y_m",
        "variation_id",
        "noise_seed",
        "action_step",
        "action_index",
        "action_name",
        "postprocessed_action",
        "clipped_action",
        "was_clipped",
    ]

    for model in MODELS:
        rows = read_csv(
            formal_root
            / model
            / "raw_action_chunks.csv"
        )

        merged_raw_rows.extend(
            rows
        )

    write_csv(
        output_dir
        / "raw_action_chunks.csv",
        raw_fields,
        merged_raw_rows,
    )

    #
    # 2. Seed-level paired action responses.
    #
    response_rows = []

    response_lookup = {}

    for model in MODELS:
        model_actions = (
            actions[
                model
            ]
        )

        for side in SIDES:
            delta_x = (
                POSITIONS[
                    side
                ][
                    "delta_x"
                ]
            )

            for variation in VARIATIONS:
                for seed in SEEDS:
                    for step in STEPS:
                        for action_name in ACTION_NAMES:
                            side_key = (
                                side,
                                variation,
                                seed,
                                step,
                                action_name,
                            )

                            nominal_key = (
                                "nominal",
                                variation,
                                seed,
                                step,
                                action_name,
                            )

                            side_post = (
                                model_actions[
                                    side_key
                                ][
                                    "postprocessed"
                                ]
                            )

                            nominal_post = (
                                model_actions[
                                    nominal_key
                                ][
                                    "postprocessed"
                                ]
                            )

                            side_clipped = (
                                model_actions[
                                    side_key
                                ][
                                    "clipped"
                                ]
                            )

                            nominal_clipped = (
                                model_actions[
                                    nominal_key
                                ][
                                    "clipped"
                                ]
                            )

                            response_post = (
                                side_post
                                - nominal_post
                            )

                            response_clipped = (
                                side_clipped
                                - nominal_clipped
                            )

                            response_key = (
                                model,
                                side,
                                variation,
                                seed,
                                step,
                                action_name,
                            )

                            response_lookup[
                                response_key
                            ] = {
                                "postprocessed":
                                    response_post,
                                "clipped":
                                    response_clipped,
                            }

                            response_rows.append(
                                {
                                    "model":
                                        model,
                                    "position_id":
                                        side,
                                    "delta_x_m":
                                        delta_x,
                                    "variation_id":
                                        variation,
                                    "noise_seed":
                                        seed,
                                    "action_step":
                                        step,
                                    "action_name":
                                        action_name,
                                    "nominal_postprocessed_action":
                                        nominal_post,
                                    "perturbed_postprocessed_action":
                                        side_post,
                                    "response_postprocessed":
                                        response_post,
                                    "nominal_clipped_action":
                                        nominal_clipped,
                                    "perturbed_clipped_action":
                                        side_clipped,
                                    "response_clipped":
                                        response_clipped,
                                }
                            )

    write_csv(
        output_dir
        / "paired_action_responses.csv",
        [
            "model",
            "position_id",
            "delta_x_m",
            "variation_id",
            "noise_seed",
            "action_step",
            "action_name",
            "nominal_postprocessed_action",
            "perturbed_postprocessed_action",
            "response_postprocessed",
            "nominal_clipped_action",
            "perturbed_clipped_action",
            "response_clipped",
        ],
        response_rows,
    )

    #
    # 3. Seed-average to the prespecified variation unit.
    #
    variation_response = {}

    for model in MODELS:
        for side in SIDES:
            for variation in VARIATIONS:
                for step in STEPS:
                    for action_name in ACTION_NAMES:
                        values = [
                            response_lookup[
                                (
                                    model,
                                    side,
                                    variation,
                                    seed,
                                    step,
                                    action_name,
                                )
                            ][
                                "postprocessed"
                            ]
                            for seed in SEEDS
                        ]

                        variation_response[
                            (
                                model,
                                side,
                                variation,
                                step,
                                action_name,
                            )
                        ] = float(
                            np.mean(
                                np.asarray(
                                    values,
                                    dtype=np.float64,
                                )
                            )
                        )

    #
    # 4. Per-joint, per-timestep mean response
    #    across 20 variation units.
    #
    timestep_rows = []

    for model in MODELS:
        for side in SIDES:
            for action_name in ACTION_NAMES:
                for step in STEPS:
                    values = [
                        variation_response[
                            (
                                model,
                                side,
                                variation,
                                step,
                                action_name,
                            )
                        ]
                        for variation
                        in VARIATIONS
                    ]

                    timestep_rows.append(
                        {
                            "model":
                                model,
                            "position_id":
                                side,
                            "delta_x_m":
                                POSITIONS[
                                    side
                                ][
                                    "delta_x"
                                ],
                            "action_name":
                                action_name,
                            "action_step":
                                step,
                            "variation_units":
                                len(values),
                            "mean_response":
                                mean_or_nan(
                                    values
                                ),
                            "sd_response_across_variations":
                                std_or_nan(
                                    values
                                ),
                        }
                    )

    write_csv(
        output_dir
        / "per_joint_per_timestep_mean_response.csv",
        [
            "model",
            "position_id",
            "delta_x_m",
            "action_name",
            "action_step",
            "variation_units",
            "mean_response",
            "sd_response_across_variations",
        ],
        timestep_rows,
    )

    #
    # 5. Cross-model response error.
    #
    response_summary_rows = []

    for side in SIDES:
        for action_name in ACTION_NAMES:
            pi_values = []
            smol_values = []
            errors = []

            sign_agreements = 0
            total = 0

            for variation in VARIATIONS:
                for step in STEPS:
                    smol = (
                        variation_response[
                            (
                                "smolvla",
                                side,
                                variation,
                                step,
                                action_name,
                            )
                        ]
                    )

                    pi05 = (
                        variation_response[
                            (
                                "pi05",
                                side,
                                variation,
                                step,
                                action_name,
                            )
                        ]
                    )

                    error = (
                        pi05
                        - smol
                    )

                    smol_values.append(
                        smol
                    )

                    pi_values.append(
                        pi05
                    )

                    errors.append(
                        error
                    )

                    if (
                        response_sign(
                            smol
                        )
                        ==
                        response_sign(
                            pi05
                        )
                    ):
                        sign_agreements += 1

                    total += 1

            errors_np = np.asarray(
                errors,
                dtype=np.float64,
            )

            rmse = float(
                np.sqrt(
                    np.mean(
                        np.square(
                            errors_np
                        )
                    )
                )
            )

            mae = float(
                np.mean(
                    np.abs(
                        errors_np
                    )
                )
            )

            response_summary_rows.append(
                {
                    "position_id":
                        side,
                    "delta_x_m":
                        POSITIONS[
                            side
                        ][
                            "delta_x"
                        ],
                    "action_name":
                        action_name,
                    "variation_units":
                        len(
                            VARIATIONS
                        ),
                    "action_steps":
                        len(
                            STEPS
                        ),
                    "comparison_points":
                        total,
                    "smolvla_mean_response":
                        mean_or_nan(
                            smol_values
                        ),
                    "pi05_mean_response":
                        mean_or_nan(
                            pi_values
                        ),
                    "pi05_minus_smolvla_mean_response_error":
                        mean_or_nan(
                            errors
                        ),
                    "response_error_rmse":
                        rmse,
                    "response_error_mae":
                        mae,
                    "sign_zero_tolerance":
                        SIGN_ZERO_TOLERANCE,
                    "sign_agreement_count":
                        sign_agreements,
                    "sign_agreement_rate":
                        (
                            sign_agreements
                            / total
                        ),
                }
            )

    write_csv(
        output_dir
        / "per_joint_response_summary.csv",
        [
            "position_id",
            "delta_x_m",
            "action_name",
            "variation_units",
            "action_steps",
            "comparison_points",
            "smolvla_mean_response",
            "pi05_mean_response",
            "pi05_minus_smolvla_mean_response_error",
            "response_error_rmse",
            "response_error_mae",
            "sign_zero_tolerance",
            "sign_agreement_count",
            "sign_agreement_rate",
        ],
        response_summary_rows,
    )

    #
    # 6. Directional asymmetry:
    #    R_plus + R_minus.
    #
    asymmetry_rows = []

    for model in MODELS:
        for action_name in ACTION_NAMES:
            values = []

            for variation in VARIATIONS:
                for step in STEPS:
                    r_minus = (
                        variation_response[
                            (
                                model,
                                "x_m005",
                                variation,
                                step,
                                action_name,
                            )
                        ]
                    )

                    r_plus = (
                        variation_response[
                            (
                                model,
                                "x_p005",
                                variation,
                                step,
                                action_name,
                            )
                        ]
                    )

                    values.append(
                        r_plus
                        + r_minus
                    )

            array = np.asarray(
                values,
                dtype=np.float64,
            )

            asymmetry_rows.append(
                {
                    "model":
                        model,
                    "action_name":
                        action_name,
                    "variation_units":
                        len(
                            VARIATIONS
                        ),
                    "action_steps":
                        len(
                            STEPS
                        ),
                    "comparison_points":
                        len(
                            values
                        ),
                    "directional_asymmetry_mean":
                        float(
                            np.mean(
                                array
                            )
                        ),
                    "directional_asymmetry_rmse":
                        float(
                            np.sqrt(
                                np.mean(
                                    np.square(
                                        array
                                    )
                                )
                            )
                        ),
                    "directional_asymmetry_mae":
                        float(
                            np.mean(
                                np.abs(
                                    array
                                )
                            )
                        ),
                }
            )

    write_csv(
        output_dir
        / "per_joint_directional_asymmetry.csv",
        [
            "model",
            "action_name",
            "variation_units",
            "action_steps",
            "comparison_points",
            "directional_asymmetry_mean",
            "directional_asymmetry_rmse",
            "directional_asymmetry_mae",
        ],
        asymmetry_rows,
    )

    #
    # 7. Exploratory success-linked descriptive summary.
    #
    success_rows = []

    for side in SIDES:
        group_conditions = {
            group: []
            for group
            in SUCCESS_GROUPS
        }

        for variation in VARIATIONS:
            for seed in SEEDS:
                smol_success = (
                    success[
                        (
                            "smolvla",
                            side,
                        )
                    ][
                        (
                            variation,
                            seed,
                        )
                    ]
                )

                pi_success = (
                    success[
                        (
                            "pi05",
                            side,
                        )
                    ][
                        (
                            variation,
                            seed,
                        )
                    ]
                )

                group = success_group(
                    smol_success,
                    pi_success,
                )

                group_conditions[
                    group
                ].append(
                    (
                        variation,
                        seed,
                    )
                )

        for group in SUCCESS_GROUPS:
            conditions = (
                group_conditions[
                    group
                ]
            )

            for model in MODELS:
                for action_name in ACTION_NAMES:
                    first_values = []
                    chunk_mean_values = []

                    for (
                        variation,
                        seed,
                    ) in conditions:
                        first_values.append(
                            response_lookup[
                                (
                                    model,
                                    side,
                                    variation,
                                    seed,
                                    0,
                                    action_name,
                                )
                            ][
                                "postprocessed"
                            ]
                        )

                        chunk_values = [
                            response_lookup[
                                (
                                    model,
                                    side,
                                    variation,
                                    seed,
                                    step,
                                    action_name,
                                )
                            ][
                                "postprocessed"
                            ]
                            for step in STEPS
                        ]

                        chunk_mean_values.append(
                            float(
                                np.mean(
                                    np.asarray(
                                        chunk_values,
                                        dtype=np.float64,
                                    )
                                )
                            )
                        )

                    success_rows.append(
                        {
                            "position_id":
                                side,
                            "delta_x_m":
                                POSITIONS[
                                    side
                                ][
                                    "delta_x"
                                ],
                            "success_group":
                                group,
                            "model":
                                model,
                            "action_name":
                                action_name,
                            "condition_pairs":
                                len(
                                    conditions
                                ),
                            "mean_first_action_step_response":
                                (
                                    mean_or_nan(
                                        first_values
                                    )
                                ),
                            "sd_first_action_step_response":
                                (
                                    std_or_nan(
                                        first_values
                                    )
                                ),
                            "mean_chunk_mean_response":
                                (
                                    mean_or_nan(
                                        chunk_mean_values
                                    )
                                ),
                            "sd_chunk_mean_response":
                                (
                                    std_or_nan(
                                        chunk_mean_values
                                    )
                                ),
                            "exploratory":
                                1,
                        }
                    )

    write_csv(
        output_dir
        / "success_linked_response_summary.csv",
        [
            "position_id",
            "delta_x_m",
            "success_group",
            "model",
            "action_name",
            "condition_pairs",
            "mean_first_action_step_response",
            "sd_first_action_step_response",
            "mean_chunk_mean_response",
            "sd_chunk_mean_response",
            "exploratory",
        ],
        success_rows,
    )

    #
    # 8. Summary metadata.
    #
    summary = {
        "experiment":
            "x_axis_action_response_v1",
        "analysis_status":
            "completed",
        "inferential_p_values_computed":
            False,
        "analysis_scope":
            (
                "Mechanistic characterization of "
                "previously frozen local XY success-rate "
                "results."
            ),
        "response_definition": {
            "negative_x":
                "A(x=0.235)-A(x=0.240)",
            "positive_x":
                "A(x=0.245)-A(x=0.240)",
        },
        "primary_action_representation":
            "postprocessed physical action",
        "secondary_action_representation":
            "MuJoCo ctrlrange clipped action",
        "summary_unit":
            (
                "variation after averaging "
                "the five noise seeds"
            ),
        "variation_units":
            20,
        "noise_seeds_per_variation":
            5,
        "action_steps":
            50,
        "action_dimensions":
            6,
        "sign_zero_tolerance":
            SIGN_ZERO_TOLERANCE,
        "global_cross_joint_l2_computed":
            False,
        "pooled_success_test_computed":
            False,
        "previous_results_pooled":
            False,
        "success_linked_analysis_exploratory":
            True,
        "success_groups":
            SUCCESS_GROUPS,
        "output_files": [
            "raw_action_chunks.csv",
            "paired_action_responses.csv",
            "per_joint_per_timestep_mean_response.csv",
            "per_joint_response_summary.csv",
            "per_joint_directional_asymmetry.csv",
            "success_linked_response_summary.csv",
        ],
    }

    summary_path = (
        output_dir
        / "analysis_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "ACTION RESPONSE ANALYSIS COMPLETED"
    )

    print(
        "No inferential p-values were computed."
    )

    print(
        "Output:",
        output_dir,
    )


def main():
    args = parse_args()

    formal_root = (
        args.formal_root.resolve()
    )

    local_xy_root = (
        args.local_xy_root.resolve()
    )

    output_dir = (
        args.output_dir.resolve()
    )

    print(
        "=== INPUT VALIDATION ==="
    )

    (
        manifests,
        actions,
        cross_model_max,
    ) = validate_formal_inputs(
        formal_root
    )

    success = validate_success_inputs(
        local_xy_root
    )

    del manifests

    print()
    print(
        "TOTAL ACTION CONDITIONS:",
        300 * 2,
    )

    print(
        "TOTAL ACTION VALUES:",
        90000 * 2,
    )

    print(
        "PAIRED ROBOT INITIAL STATE MAX DIFF:",
        f"{cross_model_max:.3e}",
    )

    if args.check_only:
        if output_dir.exists():
            raise RuntimeError(
                "CHECK-ONLY refuses because analysis "
                f"output already exists: {output_dir}"
            )

        print()
        print(
            "CHECK-ONLY PASSED"
        )

        print(
            "No Action Response aggregation was "
            "performed or displayed."
        )

        print(
            "No analysis output was created."
        )

        return

    analyze(
        formal_root=formal_root,
        output_dir=output_dir,
        actions=actions,
        success=success,
    )


if __name__ == "__main__":
    main()
