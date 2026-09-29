#!/usr/bin/env python3

import csv
import hashlib
import importlib.util
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import mujoco
import numpy as np

from so101_vla_response.ik.mink_solver import (
    ARM_JOINT_NAMES,
)


ROOT = Path.cwd()

STABLE = (
    ROOT
    / "results/closed_loop_replay_stability_v1/"
      "stable_pair_characterization_v1/stable_pairs.csv"
)

RESPONSE = (
    ROOT
    / "results/x_axis_action_response_v1/"
      "analysis/paired_action_responses.csv"
)

GEN_SCRIPT = (
    ROOT
    / "scripts/"
      "generate_lerobot_train_dataset_dense_x_v2.py"
)

ROBOT_XML = (
    ROOT
    / "assets/robots/so101/"
      "so_arm101_description/mjcf/"
      "so_arm101.xml"
)

OUT = (
    ROOT
    / "results/x_axis_action_response_v1/"
      "stable_pair_cartesian_response_v1"
)

MODELS = [
    "smolvla",
    "pi05",
]

POSITIONS = [
    "x_m005",
    "x_p005",
]

ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

ARM_ACTION_NAMES = ACTION_NAMES[:5]

TCP_SITE = "gripperframe"

TCP_ZERO_TOL_M = 1e-6


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def write_csv(
    path,
    fields,
    rows,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def sd(values):
    if len(values) <= 1:
        return 0.0
    return stdev(values)


# ============================================================
# 1. Load the same MuJoCo scene definition used by dataset/eval
# ============================================================

spec = importlib.util.spec_from_file_location(
    "dense_x_dataset_generator_for_fk",
    GEN_SCRIPT,
)

if spec is None or spec.loader is None:
    raise RuntimeError(
        f"Could not import {GEN_SCRIPT}"
    )

gen = importlib.util.module_from_spec(
    spec
)

sys.modules[
    spec.name
] = gen

spec.loader.exec_module(
    gen
)

SCENE_PATH = Path(
    gen.SCENE_PATH
).resolve()

if not SCENE_PATH.is_file():
    raise RuntimeError(
        f"Scene XML missing: {SCENE_PATH}"
    )


# ============================================================
# 2. Validate frozen robot/TCP mapping
# ============================================================

expected_joint_names = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_flex_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)

if tuple(
    ARM_JOINT_NAMES
) != expected_joint_names:
    raise RuntimeError(
        "ARM_JOINT_NAMES changed: "
        f"{ARM_JOINT_NAMES}"
    )

model = mujoco.MjModel.from_xml_path(
    str(SCENE_PATH)
)

data = mujoco.MjData(
    model
)

tcp_site_id = mujoco.mj_name2id(
    model,
    mujoco.mjtObj.mjOBJ_SITE,
    TCP_SITE,
)

if tcp_site_id < 0:
    raise RuntimeError(
        f"TCP site not found: {TCP_SITE}"
    )


qpos_addresses = {}

for joint_name in ARM_JOINT_NAMES:

    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name,
    )

    if joint_id < 0:
        raise RuntimeError(
            f"Joint not found: {joint_name}"
        )

    qpos_addresses[
        joint_name
    ] = int(
        model.jnt_qposadr[
            joint_id
        ]
    )


# ============================================================
# 3. Pure kinematic FK
#
# Important:
# - qpos is reset to model.qpos0 every call.
# - only the five arm joints are overwritten.
# - no mj_step() is performed.
# - gripperframe is upstream of gripper_joint, therefore
#   normalized gripper action is intentionally not used.
# ============================================================

def tcp_fk(
    arm_action,
):
    if len(arm_action) != 5:
        raise RuntimeError(
            "Expected five arm joints."
        )

    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0

    for (
        joint_name,
        value,
    ) in zip(
        ARM_JOINT_NAMES,
        arm_action,
        strict=True,
    ):

        data.qpos[
            qpos_addresses[
                joint_name
            ]
        ] = float(value)

    mujoco.mj_forward(
        model,
        data,
    )

    return np.asarray(
        data.site_xpos[
            tcp_site_id
        ],
        dtype=float,
    ).copy()


# ============================================================
# 4. Stable-pair set
# ============================================================

stable_rows = read_csv(
    STABLE
)

if len(stable_rows) != 35:
    raise RuntimeError(
        f"Expected 35 stable pairs, "
        f"got {len(stable_rows)}"
    )


stable_lookup = {}

for row in stable_rows:

    key = (
        row["position_id"],
        row["variation_id"],
        int(
            row[
                "noise_seed"
            ]
        ),
    )

    if key in stable_lookup:
        raise RuntimeError(
            f"Duplicate stable key: {key}"
        )

    stable_lookup[
        key
    ] = {
        "pair_index":
            int(
                row[
                    "pair_index"
                ]
            ),
        "position_id":
            row[
                "position_id"
            ],
        "variation_id":
            row[
                "variation_id"
            ],
        "noise_seed":
            int(
                row[
                    "noise_seed"
                ]
            ),
    }


# ============================================================
# 5. Load all frozen x-axis paired action responses
# ============================================================

response_rows = read_csv(
    RESPONSE
)

required = {
    "model",
    "position_id",
    "delta_x_m",
    "variation_id",
    "noise_seed",
    "action_step",
    "action_name",
    "nominal_postprocessed_action",
    "perturbed_postprocessed_action",
    "nominal_clipped_action",
    "perturbed_clipped_action",
}

missing = (
    required
    - set(
        response_rows[0]
    )
)

if missing:
    raise RuntimeError(
        f"Missing columns: "
        f"{sorted(missing)}"
    )


# Each group is one:
# model x position x variation x seed x action_step.
groups = defaultdict(
    dict
)

for row in response_rows:

    position = row[
        "position_id"
    ]

    if position not in POSITIONS:
        continue

    key = (
        row[
            "model"
        ],
        position,
        row[
            "variation_id"
        ],
        int(
            row[
                "noise_seed"
            ]
        ),
        int(
            row[
                "action_step"
            ]
        ),
    )

    action_name = row[
        "action_name"
    ]

    if action_name not in ACTION_NAMES:
        raise RuntimeError(
            f"Unexpected action: {action_name}"
        )

    if action_name in groups[key]:
        raise RuntimeError(
            f"Duplicate action row: "
            f"{key} {action_name}"
        )

    groups[key][
        action_name
    ] = row


EXPECTED_ALL_GROUPS = (
    2
    * 2
    * 20
    * 5
    * 50
)

if len(groups) != EXPECTED_ALL_GROUPS:
    raise RuntimeError(
        f"Expected "
        f"{EXPECTED_ALL_GROUPS} "
        f"condition-step groups, "
        f"got {len(groups)}"
    )


# ============================================================
# 6. Convert all frozen condition-step action targets to TCP
# ============================================================

cartesian_rows = []

for key in sorted(
    groups
):

    (
        model_name,
        position,
        variation,
        noise_seed,
        action_step,
    ) = key

    action_rows = (
        groups[key]
    )

    if set(
        action_rows
    ) != set(
        ACTION_NAMES
    ):
        raise RuntimeError(
            f"Incomplete action vector: {key}"
        )

    delta_x_m_values = {
        float(
            row[
                "delta_x_m"
            ]
        )
        for row
        in action_rows.values()
    }

    if len(
        delta_x_m_values
    ) != 1:
        raise RuntimeError(
            f"delta_x mismatch: {key}"
        )

    delta_x_m = (
        delta_x_m_values.pop()
    )

    nominal_post = [
        float(
            action_rows[
                action
            ][
                "nominal_postprocessed_action"
            ]
        )
        for action
        in ARM_ACTION_NAMES
    ]

    perturbed_post = [
        float(
            action_rows[
                action
            ][
                "perturbed_postprocessed_action"
            ]
        )
        for action
        in ARM_ACTION_NAMES
    ]

    nominal_clip = [
        float(
            action_rows[
                action
            ][
                "nominal_clipped_action"
            ]
        )
        for action
        in ARM_ACTION_NAMES
    ]

    perturbed_clip = [
        float(
            action_rows[
                action
            ][
                "perturbed_clipped_action"
            ]
        )
        for action
        in ARM_ACTION_NAMES
    ]

    nominal_tcp = tcp_fk(
        nominal_post
    )

    perturbed_tcp = tcp_fk(
        perturbed_post
    )

    nominal_tcp_clip = tcp_fk(
        nominal_clip
    )

    perturbed_tcp_clip = tcp_fk(
        perturbed_clip
    )

    response_tcp = (
        perturbed_tcp
        - nominal_tcp
    )

    response_tcp_clip = (
        perturbed_tcp_clip
        - nominal_tcp_clip
    )

    stable_key = (
        position,
        variation,
        noise_seed,
    )

    stable_source = (
        stable_lookup.get(
            stable_key
        )
    )

    stable_pair = (
        stable_source
        is not None
    )

    pair_index = (
        stable_source[
            "pair_index"
        ]
        if stable_pair
        else ""
    )

    delta_x_mm = (
        delta_x_m
        * 1000.0
    )

    d_tcp_x_mm = (
        response_tcp[0]
        * 1000.0
    )

    d_tcp_y_mm = (
        response_tcp[1]
        * 1000.0
    )

    d_tcp_z_mm = (
        response_tcp[2]
        * 1000.0
    )

    d_tcp_norm_mm = (
        float(
            np.linalg.norm(
                response_tcp
            )
        )
        * 1000.0
    )

    d_tcp_x_clip_mm = (
        response_tcp_clip[0]
        * 1000.0
    )

    cartesian_rows.append(
        {
            "pair_index":
                pair_index,
            "stable_pair":
                int(
                    stable_pair
                ),
            "model":
                model_name,
            "position_id":
                position,
            "delta_x_m":
                delta_x_m,
            "variation_id":
                variation,
            "noise_seed":
                noise_seed,
            "action_step":
                action_step,

            "nominal_tcp_x_m":
                nominal_tcp[0],
            "nominal_tcp_y_m":
                nominal_tcp[1],
            "nominal_tcp_z_m":
                nominal_tcp[2],

            "perturbed_tcp_x_m":
                perturbed_tcp[0],
            "perturbed_tcp_y_m":
                perturbed_tcp[1],
            "perturbed_tcp_z_m":
                perturbed_tcp[2],

            "d_tcp_x_mm":
                d_tcp_x_mm,
            "d_tcp_y_mm":
                d_tcp_y_mm,
            "d_tcp_z_mm":
                d_tcp_z_mm,
            "d_tcp_norm_mm":
                d_tcp_norm_mm,

            "response_ratio_x":
                (
                    response_tcp[0]
                    / delta_x_m
                ),

            "same_direction_x":
                int(
                    (
                        response_tcp[0]
                        * delta_x_m
                    )
                    > TCP_ZERO_TOL_M
                    * abs(
                        delta_x_m
                    )
                ),

            "opposite_direction_x":
                int(
                    (
                        response_tcp[0]
                        * delta_x_m
                    )
                    < -TCP_ZERO_TOL_M
                    * abs(
                        delta_x_m
                    )
                ),

            "near_zero_x":
                int(
                    abs(
                        response_tcp[0]
                    )
                    <= TCP_ZERO_TOL_M
                ),

            "d_tcp_x_clipped_mm":
                d_tcp_x_clip_mm,

            "post_minus_clipped_d_tcp_x_mm":
                (
                    d_tcp_x_mm
                    - d_tcp_x_clip_mm
                ),
        }
    )


if len(
    cartesian_rows
) != EXPECTED_ALL_GROUPS:
    raise RuntimeError(
        "Cartesian row count mismatch."
    )


stable_cartesian = [
    row
    for row in cartesian_rows
    if int(
        row[
            "stable_pair"
        ]
    ) == 1
]

EXPECTED_STABLE_ROWS = (
    35
    * 2
    * 50
)

if len(
    stable_cartesian
) != EXPECTED_STABLE_ROWS:
    raise RuntimeError(
        f"Expected "
        f"{EXPECTED_STABLE_ROWS} "
        f"stable Cartesian rows, "
        f"got "
        f"{len(stable_cartesian)}"
    )


# ============================================================
# 7. Pair-level Cartesian response features
# ============================================================

stable_groups = defaultdict(
    list
)

for row in stable_cartesian:

    key = (
        int(
            row[
                "pair_index"
            ]
        ),
        row[
            "position_id"
        ],
        row[
            "model"
        ],
    )

    stable_groups[
        key
    ].append(
        row
    )


if len(
    stable_groups
) != 35 * 2:
    raise RuntimeError(
        "Stable pair/model group count mismatch."
    )


pair_features = []

for (
    pair_index,
    position,
    model_name,
), rows in sorted(
    stable_groups.items()
):

    rows = sorted(
        rows,
        key=lambda row:
            int(
                row[
                    "action_step"
                ]
            ),
    )

    steps = [
        int(
            row[
                "action_step"
            ]
        )
        for row in rows
    ]

    if steps != list(
        range(50)
    ):
        raise RuntimeError(
            f"{pair_index}/{model_name}: "
            "steps are not 0..49"
        )

    dx = [
        float(
            row[
                "d_tcp_x_mm"
            ]
        )
        for row in rows
    ]

    dy = [
        float(
            row[
                "d_tcp_y_mm"
            ]
        )
        for row in rows
    ]

    dz = [
        float(
            row[
                "d_tcp_z_mm"
            ]
        )
        for row in rows
    ]

    norms = [
        float(
            row[
                "d_tcp_norm_mm"
            ]
        )
        for row in rows
    ]

    clipped_dx = [
        float(
            row[
                "d_tcp_x_clipped_mm"
            ]
        )
        for row in rows
    ]

    delta_x_m = float(
        rows[0][
            "delta_x_m"
        ]
    )

    delta_x_mm = (
        delta_x_m
        * 1000.0
    )

    sign = (
        1.0
        if delta_x_m > 0
        else -1.0
    )

    chunk_dx = mean(dx)

    step49_dx = dx[-1]

    pair_features.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                position,
            "model":
                model_name,
            "variation_id":
                rows[0][
                    "variation_id"
                ],
            "noise_seed":
                rows[0][
                    "noise_seed"
                ],

            "delta_x_mm":
                delta_x_mm,

            "first_d_tcp_x_mm":
                dx[0],
            "chunk_mean_d_tcp_x_mm":
                chunk_dx,
            "step49_d_tcp_x_mm":
                step49_dx,

            "chunk_mean_d_tcp_y_mm":
                mean(dy),
            "chunk_mean_d_tcp_z_mm":
                mean(dz),

            "chunk_mean_tcp_response_norm_mm":
                mean(norms),

            "chunk_abs_mean_d_tcp_x_mm":
                mean(
                    abs(value)
                    for value in dx
                ),

            "chunk_rms_d_tcp_x_mm":
                math.sqrt(
                    mean(
                        value * value
                        for value in dx
                    )
                ),

            "chunk_response_ratio_x":
                (
                    chunk_dx
                    / delta_x_mm
                ),

            "step49_response_ratio_x":
                (
                    step49_dx
                    / delta_x_mm
                ),

            "chunk_mean_toward_object_x_mm":
                (
                    sign
                    * chunk_dx
                ),

            "step49_toward_object_x_mm":
                (
                    sign
                    * step49_dx
                ),

            "same_direction_step_fraction":
                mean(
                    int(
                        row[
                            "same_direction_x"
                        ]
                    )
                    for row in rows
                ),

            "opposite_direction_step_fraction":
                mean(
                    int(
                        row[
                            "opposite_direction_x"
                        ]
                    )
                    for row in rows
                ),

            "near_zero_step_fraction":
                mean(
                    int(
                        row[
                            "near_zero_x"
                        ]
                    )
                    for row in rows
                ),

            "chunk_mean_d_tcp_x_clipped_mm":
                mean(
                    clipped_dx
                ),

            "max_abs_post_minus_clipped_d_tcp_x_mm":
                max(
                    abs(
                        float(
                            row[
                                "post_minus_clipped_d_tcp_x_mm"
                            ]
                        )
                    )
                    for row in rows
                ),
        }
    )


# ============================================================
# 8. Stable position/model summary
# ============================================================

stable_summary = []

for position in POSITIONS:

    expected_n = (
        14
        if position
        == "x_m005"
        else 21
    )

    for model_name in MODELS:

        rows = [
            row
            for row
            in pair_features
            if (
                row[
                    "position_id"
                ]
                == position
                and row[
                    "model"
                ]
                == model_name
            )
        ]

        if len(
            rows
        ) != expected_n:
            raise RuntimeError(
                f"{position}/{model_name}: "
                f"expected "
                f"{expected_n} pairs, "
                f"got {len(rows)}"
            )

        chunk = [
            float(
                row[
                    "chunk_mean_d_tcp_x_mm"
                ]
            )
            for row in rows
        ]

        step49 = [
            float(
                row[
                    "step49_d_tcp_x_mm"
                ]
            )
            for row in rows
        ]

        toward_chunk = [
            float(
                row[
                    "chunk_mean_toward_object_x_mm"
                ]
            )
            for row in rows
        ]

        toward49 = [
            float(
                row[
                    "step49_toward_object_x_mm"
                ]
            )
            for row in rows
        ]

        ratios = [
            float(
                row[
                    "chunk_response_ratio_x"
                ]
            )
            for row in rows
        ]

        ratios49 = [
            float(
                row[
                    "step49_response_ratio_x"
                ]
            )
            for row in rows
        ]

        stable_summary.append(
            {
                "position_id":
                    position,
                "model":
                    model_name,
                "stable_pair_units":
                    len(rows),

                "chunk_mean_d_tcp_x_mm_mean":
                    mean(chunk),
                "chunk_mean_d_tcp_x_mm_median":
                    median(chunk),
                "chunk_mean_d_tcp_x_mm_sd":
                    sd(chunk),

                "step49_d_tcp_x_mm_mean":
                    mean(step49),
                "step49_d_tcp_x_mm_median":
                    median(step49),
                "step49_d_tcp_x_mm_sd":
                    sd(step49),

                "chunk_response_ratio_x_mean":
                    mean(ratios),
                "step49_response_ratio_x_mean":
                    mean(ratios49),

                "chunk_mean_toward_object_x_mm_mean":
                    mean(
                        toward_chunk
                    ),

                "step49_toward_object_x_mm_mean":
                    mean(
                        toward49
                    ),

                "pairs_chunk_mean_toward_object":
                    sum(
                        value > 0
                        for value
                        in toward_chunk
                    ),

                "pairs_chunk_mean_opposite_object":
                    sum(
                        value < 0
                        for value
                        in toward_chunk
                    ),

                "pairs_step49_toward_object":
                    sum(
                        value > 0
                        for value
                        in toward49
                    ),

                "same_direction_step_fraction_mean":
                    mean(
                        float(
                            row[
                                "same_direction_step_fraction"
                            ]
                        )
                        for row in rows
                    ),

                "max_abs_post_minus_clipped_d_tcp_x_mm":
                    max(
                        float(
                            row[
                                "max_abs_post_minus_clipped_d_tcp_x_mm"
                            ]
                        )
                        for row in rows
                    ),
            }
        )


# ============================================================
# 9. All-condition FK sanity summary
#
# This is not part of stable-pair inference.
# It lets us compare this FK implementation against the prior
# read-only Cartesian inspection.
# ============================================================

all_condition_summary = []

for position in POSITIONS:

    for model_name in MODELS:

        rows = [
            row
            for row
            in cartesian_rows
            if (
                row[
                    "position_id"
                ]
                == position
                and row[
                    "model"
                ]
                == model_name
            )
        ]

        if len(
            rows
        ) != 100 * 50:
            raise RuntimeError(
                f"All-condition count mismatch: "
                f"{position}/{model_name}"
            )

        chunk_mean = mean(
            float(
                row[
                    "d_tcp_x_mm"
                ]
            )
            for row in rows
        )

        step49_rows = [
            row
            for row in rows
            if int(
                row[
                    "action_step"
                ]
            ) == 49
        ]

        step49_mean = mean(
            float(
                row[
                    "d_tcp_x_mm"
                ]
            )
            for row
            in step49_rows
        )

        delta_x_mm = (
            float(
                rows[0][
                    "delta_x_m"
                ]
            )
            * 1000.0
        )

        all_condition_summary.append(
            {
                "position_id":
                    position,
                "model":
                    model_name,
                "condition_units":
                    100,
                "chunk_mean_d_tcp_x_mm":
                    chunk_mean,
                "step49_mean_d_tcp_x_mm":
                    step49_mean,
                "chunk_response_ratio_x":
                    (
                        chunk_mean
                        / delta_x_mm
                    ),
                "step49_response_ratio_x":
                    (
                        step49_mean
                        / delta_x_mm
                    ),
            }
        )


# ============================================================
# 10. Pair-matched winner / loser summary
# ============================================================

pair_lookup = {
    (
        int(
            row[
                "pair_index"
            ]
        ),
        row[
            "model"
        ],
    ):
        row
    for row
    in pair_features
}


winner_loser_rows = []

for stable_row in stable_rows:

    pair_index = int(
        stable_row[
            "pair_index"
        ]
    )

    position = stable_row[
        "position_id"
    ]

    winner = (
        "pi05"
        if position
        == "x_m005"
        else "smolvla"
    )

    loser = (
        "smolvla"
        if winner
        == "pi05"
        else "pi05"
    )

    winner_row = pair_lookup[
        (
            pair_index,
            winner,
        )
    ]

    loser_row = pair_lookup[
        (
            pair_index,
            loser,
        )
    ]

    winner_loser_rows.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                position,
            "stable_winner":
                winner,
            "stable_loser":
                loser,

            "winner_chunk_mean_d_tcp_x_mm":
                winner_row[
                    "chunk_mean_d_tcp_x_mm"
                ],

            "loser_chunk_mean_d_tcp_x_mm":
                loser_row[
                    "chunk_mean_d_tcp_x_mm"
                ],

            "winner_chunk_mean_toward_object_x_mm":
                winner_row[
                    "chunk_mean_toward_object_x_mm"
                ],

            "loser_chunk_mean_toward_object_x_mm":
                loser_row[
                    "chunk_mean_toward_object_x_mm"
                ],

            "winner_step49_d_tcp_x_mm":
                winner_row[
                    "step49_d_tcp_x_mm"
                ],

            "loser_step49_d_tcp_x_mm":
                loser_row[
                    "step49_d_tcp_x_mm"
                ],

            "winner_minus_loser_toward_object_chunk_mm":
                (
                    float(
                        winner_row[
                            "chunk_mean_toward_object_x_mm"
                        ]
                    )
                    - float(
                        loser_row[
                            "chunk_mean_toward_object_x_mm"
                        ]
                    )
                ),
        }
    )


# ============================================================
# 11. Write outputs only after all validation succeeds
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=False,
)

write_csv(
    OUT
    / "stable_cartesian_response_steps.csv",
    list(
        stable_cartesian[
            0
        ].keys()
    ),
    stable_cartesian,
)

write_csv(
    OUT
    / "stable_pair_cartesian_features.csv",
    list(
        pair_features[
            0
        ].keys()
    ),
    pair_features,
)

write_csv(
    OUT
    / "stable_cartesian_summary.csv",
    list(
        stable_summary[
            0
        ].keys()
    ),
    stable_summary,
)

write_csv(
    OUT
    / "all_condition_fk_sanity_summary.csv",
    list(
        all_condition_summary[
            0
        ].keys()
    ),
    all_condition_summary,
)

write_csv(
    OUT
    / "stable_winner_loser_cartesian.csv",
    list(
        winner_loser_rows[
            0
        ].keys()
    ),
    winner_loser_rows,
)


summary = {
    "analysis_id":
        "stable_pair_cartesian_response_v1",

    "analysis_type":
        "read_only_post_hoc_kinematic_characterization",

    "new_rollouts":
        0,

    "confirmatory_inference":
        False,

    "p_values":
        False,

    "tcp_site":
        TCP_SITE,

    "scene_path":
        str(
            SCENE_PATH.relative_to(
                ROOT
            )
        ),

    "arm_joint_names":
        list(
            ARM_JOINT_NAMES
        ),

    "primary_action_representation":
        "postprocessed physical action",

    "secondary_action_representation":
        "MuJoCo ctrlrange clipped action",

    "fk_definition":
        (
            "Reset MuJoCo qpos to model.qpos0, "
            "replace the five SO-101 arm joint qpos "
            "with one action-step target vector, run "
            "mujoco.mj_forward without physics stepping, "
            "and read world-frame gripperframe site_xpos."
        ),

    "response_definition":
        (
            "Cartesian TCP target at perturbed observation "
            "minus Cartesian TCP target at nominal observation "
            "for the same model, variation, seed, and action step."
        ),

    "stable_pair_count":
        35,

    "stable_cartesian_rows":
        len(
            stable_cartesian
        ),

    "interpretation_limits": [
        (
            "These are commanded/kinematic TCP target "
            "positions, not dynamically realized TCP "
            "trajectories."
        ),
        (
            "No mj_step is executed in this analysis."
        ),
        (
            "The stable set is outcome-selected and "
            "post-hoc."
        ),
        (
            "Cartesian response association does not "
            "establish a causal mechanism of success."
        ),
    ],
}


(
    OUT
    / "summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
)


source_paths = [
    STABLE,
    RESPONSE,
    GEN_SCRIPT,
    SCENE_PATH,
    ROBOT_XML,
    ROOT
    / "src/so101_vla_response/ik/"
      "mink_solver.py",
]

with (
    OUT
    / "source_inputs.sha256"
).open(
    "w",
    encoding="utf-8",
) as f:

    for path in source_paths:

        if not path.is_file():
            raise RuntimeError(
                f"Source missing: "
                f"{path}"
            )

        f.write(
            f"{sha256(path)}  "
            f"{path.relative_to(ROOT)}\n"
        )


# ============================================================
# 12. Console report
# ============================================================

print(
    "=== FK DEFINITION ==="
)
print(
    "scene:",
    SCENE_PATH.relative_to(
        ROOT
    ),
)
print(
    "TCP:",
    TCP_SITE,
)
print(
    "arm joints:",
    list(
        ARM_JOINT_NAMES
    ),
)
print(
    "mj_step: NEVER"
)

print()
print(
    "=== ALL-CONDITION FK SANITY ==="
)

for row in all_condition_summary:

    print(
        f"{row['position_id']:7s} "
        f"{row['model']:8s} "
        f"chunk_dTCPx="
        f"{row['chunk_mean_d_tcp_x_mm']:+.3f}mm "
        f"step49="
        f"{row['step49_mean_d_tcp_x_mm']:+.3f}mm "
        f"ratio_chunk="
        f"{row['chunk_response_ratio_x']:+.3f} "
        f"ratio49="
        f"{row['step49_response_ratio_x']:+.3f}"
    )


print()
print(
    "=== STABLE-PAIR CARTESIAN SUMMARY ==="
)

for row in stable_summary:

    print(
        f"{row['position_id']:7s} "
        f"{row['model']:8s} "
        f"n={row['stable_pair_units']:2d} "
        f"chunk_dTCPx="
        f"{row['chunk_mean_d_tcp_x_mm_mean']:+.3f}mm "
        f"step49="
        f"{row['step49_d_tcp_x_mm_mean']:+.3f}mm "
        f"ratio_chunk="
        f"{row['chunk_response_ratio_x_mean']:+.3f} "
        f"ratio49="
        f"{row['step49_response_ratio_x_mean']:+.3f} "
        f"toward_pairs="
        f"{row['pairs_chunk_mean_toward_object']}/"
        f"{row['stable_pair_units']} "
        f"same_dir_steps="
        f"{row['same_direction_step_fraction_mean']:.3f}"
    )


print()
print(
    "=== STABLE WINNER VS LOSER TCP-X ==="
)

for position in POSITIONS:

    rows = [
        row
        for row
        in winner_loser_rows
        if row[
            "position_id"
        ] == position
    ]

    diffs = [
        float(
            row[
                "winner_minus_loser_toward_object_chunk_mm"
            ]
        )
        for row in rows
    ]

    print(
        f"{position}: "
        f"winner has more toward-object "
        f"chunk response in "
        f"{sum(value > 0 for value in diffs)}/"
        f"{len(diffs)} pairs; "
        f"mean winner-loser="
        f"{mean(diffs):+.3f}mm"
    )


print()
print(
    "STABLE PAIR CARTESIAN RESPONSE V1 "
    "READ-ONLY ANALYSIS PASSED"
)
