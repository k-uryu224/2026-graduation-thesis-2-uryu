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
import yaml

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

FROZEN_CART = (
    ROOT
    / "results/x_axis_action_response_v1/"
      "stable_pair_cartesian_response_v1/"
      "stable_cartesian_response_steps.csv"
)

TASK_CONFIG = (
    ROOT
    / "configs/task/pick_object.yaml"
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
      "stable_pair_initial_chunk_geometry_v1"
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

NOMINAL_OBJECT_X_M = 0.240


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


def unit(v):
    v = np.asarray(
        v,
        dtype=float,
    )

    n = float(
        np.linalg.norm(v)
    )

    if n <= 0:
        raise RuntimeError(
            "Zero-length vector."
        )

    return v / n


def vector_angle_deg(
    a,
    b,
):
    a = unit(a)
    b = unit(b)

    dot = float(
        np.clip(
            np.dot(a, b),
            -1.0,
            1.0,
        )
    )

    return math.degrees(
        math.acos(dot)
    )


def rotation_delta_angle_deg(
    nominal_rotation,
    perturbed_rotation,
):
    delta = (
        perturbed_rotation
        @ nominal_rotation.T
    )

    value = (
        float(
            np.trace(delta)
        )
        - 1.0
    ) / 2.0

    value = float(
        np.clip(
            value,
            -1.0,
            1.0,
        )
    )

    return math.degrees(
        math.acos(value)
    )


def signed_xz_tilt_deg(
    approach_axis,
):
    approach_axis = unit(
        approach_axis
    )

    return math.degrees(
        math.atan2(
            float(
                approach_axis[0]
            ),
            float(
                -approach_axis[2]
            ),
        )
    )


# ============================================================
# 1. Load and validate frozen task orientation definition
# ============================================================

with TASK_CONFIG.open(
    encoding="utf-8"
) as f:
    task_config = yaml.safe_load(f)

task = task_config["task"]
tcp = task["tcp"]

if tcp["site"] != "gripperframe":
    raise RuntimeError(
        "Unexpected TCP site."
    )

if (
    tcp["approach_axis"]["local_axis"]
    != "x"
):
    raise RuntimeError(
        "Unexpected local approach axis."
    )

if (
    tcp["pinch_axis"]["local_axis"]
    != "z"
):
    raise RuntimeError(
        "Unexpected local pinch axis."
    )

if (
    tcp["approach_axis"]["tilt_reference"]
    != "world_negative_z"
):
    raise RuntimeError(
        "Unexpected tilt reference."
    )

if (
    tcp["approach_axis"]["tilt_toward"]
    != "world_positive_x"
):
    raise RuntimeError(
        "Unexpected tilt direction."
    )

TCP_SITE = tcp["site"]

GRASP_OFFSET_M = np.asarray(
    tcp["targets"]["grasp"]["offset_m"],
    dtype=float,
)

GRASP_TILT_DEG = float(
    tcp["targets"]["grasp"][
        "approach_tilt_deg"
    ]
)


# ============================================================
# 2. Import same scene used by original dataset/evaluation
# ============================================================

spec = importlib.util.spec_from_file_location(
    "dense_x_dataset_generator_geometry",
    GEN_SCRIPT,
)

if (
    spec is None
    or spec.loader is None
):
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

OBJECT_Z_M = float(
    gen.OBJECT_Z_M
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
        f"TCP site missing: {TCP_SITE}"
    )


expected_joints = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_flex_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)

if tuple(
    ARM_JOINT_NAMES
) != expected_joints:
    raise RuntimeError(
        f"Unexpected ARM_JOINT_NAMES: "
        f"{ARM_JOINT_NAMES}"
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
            f"Joint missing: {joint_name}"
        )

    qpos_addresses[
        joint_name
    ] = int(
        model.jnt_qposadr[
            joint_id
        ]
    )


# ============================================================
# 3. Pure commanded-target FK
# ============================================================

def pose_fk(
    arm_action,
):
    if len(arm_action) != 5:
        raise RuntimeError(
            "Expected five arm actions."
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

    position = np.asarray(
        data.site_xpos[
            tcp_site_id
        ],
        dtype=float,
    ).copy()

    rotation = np.asarray(
        data.site_xmat[
            tcp_site_id
        ],
        dtype=float,
    ).reshape(
        3,
        3,
    ).copy()

    return (
        position,
        rotation,
    )


# ============================================================
# 4. Stable 35-pair lookup
# ============================================================

stable_rows = read_csv(
    STABLE
)

if len(stable_rows) != 35:
    raise RuntimeError(
        "Expected 35 stable pairs."
    )


stable_lookup = {}

for row in stable_rows:

    key = (
        row["position_id"],
        row["variation_id"],
        int(row["noise_seed"]),
    )

    if key in stable_lookup:
        raise RuntimeError(
            f"Duplicate stable key: {key}"
        )

    stable_lookup[key] = {
        "pair_index":
            int(row["pair_index"]),
        "position_id":
            row["position_id"],
        "object_x_m":
            float(row["object_x_m"]),
        "object_y_m":
            float(row["object_y_m"]),
        "variation_id":
            row["variation_id"],
        "noise_seed":
            int(row["noise_seed"]),
    }


# ============================================================
# 5. Frozen Cartesian rows for exact FK cross-check
# ============================================================

frozen_cart_rows = read_csv(
    FROZEN_CART
)

if len(
    frozen_cart_rows
) != 3500:
    raise RuntimeError(
        "Expected 3500 frozen Cartesian rows."
    )


frozen_cart_lookup = {}

for row in frozen_cart_rows:

    key = (
        int(row["pair_index"]),
        row["model"],
        int(row["action_step"]),
    )

    if key in frozen_cart_lookup:
        raise RuntimeError(
            f"Duplicate frozen Cartesian row: {key}"
        )

    frozen_cart_lookup[
        key
    ] = row


# ============================================================
# 6. Load paired actions for stable conditions
# ============================================================

response_rows = read_csv(
    RESPONSE
)

groups = defaultdict(
    dict
)

for row in response_rows:

    stable_key = (
        row["position_id"],
        row["variation_id"],
        int(row["noise_seed"]),
    )

    stable_source = stable_lookup.get(
        stable_key
    )

    if stable_source is None:
        continue

    key = (
        stable_source[
            "pair_index"
        ],
        row["model"],
        int(row["action_step"]),
    )

    action_name = row[
        "action_name"
    ]

    if action_name in groups[key]:
        raise RuntimeError(
            f"Duplicate action: "
            f"{key}/{action_name}"
        )

    groups[key][
        action_name
    ] = row


EXPECTED_GROUPS = (
    35
    * 2
    * 50
)

if len(groups) != EXPECTED_GROUPS:
    raise RuntimeError(
        f"Expected "
        f"{EXPECTED_GROUPS} "
        f"stable pair/model/step groups, "
        f"got {len(groups)}"
    )


# ============================================================
# 7. Geometry for every stable pair/model/action-step
# ============================================================

WORLD_NEG_Z = np.asarray(
    [0.0, 0.0, -1.0],
    dtype=float,
)

LOCAL_APPROACH_X = np.asarray(
    [1.0, 0.0, 0.0],
    dtype=float,
)

LOCAL_PINCH_Z = np.asarray(
    [0.0, 0.0, 1.0],
    dtype=float,
)


step_rows = []

max_fk_position_error_m = 0.0

for key in sorted(groups):

    (
        pair_index,
        model_name,
        action_step,
    ) = key

    action_rows = groups[key]

    if set(
        action_rows
    ) != set(
        ACTION_NAMES
    ):
        raise RuntimeError(
            f"Incomplete action vector: {key}"
        )

    sample = next(
        iter(
            action_rows.values()
        )
    )

    stable_key = (
        sample["position_id"],
        sample["variation_id"],
        int(sample["noise_seed"]),
    )

    source = stable_lookup[
        stable_key
    ]

    delta_x_m = float(
        sample["delta_x_m"]
    )

    expected_delta_x = (
        source["object_x_m"]
        - NOMINAL_OBJECT_X_M
    )

    if not math.isclose(
        delta_x_m,
        expected_delta_x,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "Object-x / delta-x mismatch."
        )


    nominal_arm = [
        float(
            action_rows[
                action_name
            ][
                "nominal_postprocessed_action"
            ]
        )
        for action_name
        in ARM_ACTION_NAMES
    ]

    perturbed_arm = [
        float(
            action_rows[
                action_name
            ][
                "perturbed_postprocessed_action"
            ]
        )
        for action_name
        in ARM_ACTION_NAMES
    ]


    (
        nominal_tcp,
        nominal_rot,
    ) = pose_fk(
        nominal_arm
    )

    (
        perturbed_tcp,
        perturbed_rot,
    ) = pose_fk(
        perturbed_arm
    )


    # --------------------------------------------------------
    # Exact consistency check against already-frozen
    # Stable Pair Cartesian Response v1.
    # --------------------------------------------------------

    frozen_key = (
        pair_index,
        model_name,
        action_step,
    )

    frozen = frozen_cart_lookup[
        frozen_key
    ]

    frozen_nominal = np.asarray(
        [
            float(
                frozen[
                    "nominal_tcp_x_m"
                ]
            ),
            float(
                frozen[
                    "nominal_tcp_y_m"
                ]
            ),
            float(
                frozen[
                    "nominal_tcp_z_m"
                ]
            ),
        ],
        dtype=float,
    )

    frozen_perturbed = np.asarray(
        [
            float(
                frozen[
                    "perturbed_tcp_x_m"
                ]
            ),
            float(
                frozen[
                    "perturbed_tcp_y_m"
                ]
            ),
            float(
                frozen[
                    "perturbed_tcp_z_m"
                ]
            ),
        ],
        dtype=float,
    )

    fk_error = max(
        float(
            np.max(
                np.abs(
                    nominal_tcp
                    - frozen_nominal
                )
            )
        ),
        float(
            np.max(
                np.abs(
                    perturbed_tcp
                    - frozen_perturbed
                )
            )
        ),
    )

    max_fk_position_error_m = max(
        max_fk_position_error_m,
        fk_error,
    )

    if fk_error > 1e-12:
        raise RuntimeError(
            f"FK mismatch at {frozen_key}: "
            f"{fk_error}"
        )


    nominal_object = np.asarray(
        [
            NOMINAL_OBJECT_X_M,
            0.0,
            OBJECT_Z_M,
        ],
        dtype=float,
    )

    perturbed_object = np.asarray(
        [
            source["object_x_m"],
            source["object_y_m"],
            OBJECT_Z_M,
        ],
        dtype=float,
    )


    nominal_rel = (
        nominal_tcp
        - nominal_object
    )

    perturbed_rel = (
        perturbed_tcp
        - perturbed_object
    )

    d_tcp = (
        perturbed_tcp
        - nominal_tcp
    )


    nominal_approach = unit(
        nominal_rot
        @ LOCAL_APPROACH_X
    )

    perturbed_approach = unit(
        perturbed_rot
        @ LOCAL_APPROACH_X
    )

    nominal_pinch = unit(
        nominal_rot
        @ LOCAL_PINCH_Z
    )

    perturbed_pinch = unit(
        perturbed_rot
        @ LOCAL_PINCH_Z
    )


    nominal_tilt = vector_angle_deg(
        nominal_approach,
        WORLD_NEG_Z,
    )

    perturbed_tilt = vector_angle_deg(
        perturbed_approach,
        WORLD_NEG_Z,
    )

    nominal_signed_xz_tilt = (
        signed_xz_tilt_deg(
            nominal_approach
        )
    )

    perturbed_signed_xz_tilt = (
        signed_xz_tilt_deg(
            perturbed_approach
        )
    )

    orientation_response_deg = (
        rotation_delta_angle_deg(
            nominal_rot,
            perturbed_rot,
        )
    )


    gripper_row = action_rows[
        "gripper"
    ]

    nominal_gripper = float(
        gripper_row[
            "nominal_postprocessed_action"
        ]
    )

    perturbed_gripper = float(
        gripper_row[
            "perturbed_postprocessed_action"
        ]
    )

    nominal_gripper_clipped = float(
        gripper_row[
            "nominal_clipped_action"
        ]
    )

    perturbed_gripper_clipped = float(
        gripper_row[
            "perturbed_clipped_action"
        ]
    )


    step_rows.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                source[
                    "position_id"
                ],
            "model":
                model_name,
            "variation_id":
                source[
                    "variation_id"
                ],
            "noise_seed":
                source[
                    "noise_seed"
                ],
            "action_step":
                action_step,

            "nominal_object_x_m":
                NOMINAL_OBJECT_X_M,
            "perturbed_object_x_m":
                source[
                    "object_x_m"
                ],
            "object_y_m":
                source[
                    "object_y_m"
                ],
            "object_z_m":
                OBJECT_Z_M,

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

            "nominal_rel_object_x_mm":
                nominal_rel[0]
                * 1000.0,
            "nominal_rel_object_y_mm":
                nominal_rel[1]
                * 1000.0,
            "nominal_rel_object_z_mm":
                nominal_rel[2]
                * 1000.0,

            "perturbed_rel_object_x_mm":
                perturbed_rel[0]
                * 1000.0,
            "perturbed_rel_object_y_mm":
                perturbed_rel[1]
                * 1000.0,
            "perturbed_rel_object_z_mm":
                perturbed_rel[2]
                * 1000.0,

            "d_tcp_x_mm":
                d_tcp[0]
                * 1000.0,
            "d_tcp_y_mm":
                d_tcp[1]
                * 1000.0,
            "d_tcp_z_mm":
                d_tcp[2]
                * 1000.0,

            "nominal_approach_x":
                nominal_approach[0],
            "nominal_approach_y":
                nominal_approach[1],
            "nominal_approach_z":
                nominal_approach[2],

            "perturbed_approach_x":
                perturbed_approach[0],
            "perturbed_approach_y":
                perturbed_approach[1],
            "perturbed_approach_z":
                perturbed_approach[2],

            "nominal_pinch_x":
                nominal_pinch[0],
            "nominal_pinch_y":
                nominal_pinch[1],
            "nominal_pinch_z":
                nominal_pinch[2],

            "perturbed_pinch_x":
                perturbed_pinch[0],
            "perturbed_pinch_y":
                perturbed_pinch[1],
            "perturbed_pinch_z":
                perturbed_pinch[2],

            "nominal_approach_tilt_from_neg_z_deg":
                nominal_tilt,
            "perturbed_approach_tilt_from_neg_z_deg":
                perturbed_tilt,

            "nominal_signed_xz_approach_tilt_deg":
                nominal_signed_xz_tilt,
            "perturbed_signed_xz_approach_tilt_deg":
                perturbed_signed_xz_tilt,

            "orientation_response_angle_deg":
                orientation_response_deg,

            "nominal_gripper_target":
                nominal_gripper,
            "perturbed_gripper_target":
                perturbed_gripper,
            "gripper_response":
                (
                    perturbed_gripper
                    - nominal_gripper
                ),

            "nominal_gripper_clipped":
                nominal_gripper_clipped,
            "perturbed_gripper_clipped":
                perturbed_gripper_clipped,
        }
    )


if len(step_rows) != 3500:
    raise RuntimeError(
        f"Expected 3500 step rows, "
        f"got {len(step_rows)}"
    )


# ============================================================
# 8. Pair/model features
# ============================================================

step_groups = defaultdict(
    list
)

for row in step_rows:

    key = (
        int(row["pair_index"]),
        row["position_id"],
        row["model"],
    )

    step_groups[
        key
    ].append(
        row
    )


if len(step_groups) != 70:
    raise RuntimeError(
        "Expected 70 pair/model groups."
    )


feature_rows = []

for (
    pair_index,
    position,
    model_name,
), rows in sorted(
    step_groups.items()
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

    if [
        int(
            row[
                "action_step"
            ]
        )
        for row in rows
    ] != list(range(50)):
        raise RuntimeError(
            f"Bad steps: "
            f"{pair_index}/{model_name}"
        )


    def col(name):
        return [
            float(
                row[name]
            )
            for row in rows
        ]


    nominal_rel_x = col(
        "nominal_rel_object_x_mm"
    )

    perturbed_rel_x = col(
        "perturbed_rel_object_x_mm"
    )

    nominal_rel_y = col(
        "nominal_rel_object_y_mm"
    )

    perturbed_rel_y = col(
        "perturbed_rel_object_y_mm"
    )

    nominal_rel_z = col(
        "nominal_rel_object_z_mm"
    )

    perturbed_rel_z = col(
        "perturbed_rel_object_z_mm"
    )

    dx = col(
        "d_tcp_x_mm"
    )

    dy = col(
        "d_tcp_y_mm"
    )

    dz = col(
        "d_tcp_z_mm"
    )

    nominal_tilt = col(
        "nominal_signed_xz_approach_tilt_deg"
    )

    perturbed_tilt = col(
        "perturbed_signed_xz_approach_tilt_deg"
    )

    orientation_response = col(
        "orientation_response_angle_deg"
    )

    nominal_gripper = col(
        "nominal_gripper_target"
    )

    perturbed_gripper = col(
        "perturbed_gripper_target"
    )

    gripper_response = col(
        "gripper_response"
    )


    feature_rows.append(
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

            "nominal_chunk_mean_rel_object_x_mm":
                mean(
                    nominal_rel_x
                ),
            "nominal_step49_rel_object_x_mm":
                nominal_rel_x[-1],

            "perturbed_chunk_mean_rel_object_x_mm":
                mean(
                    perturbed_rel_x
                ),
            "perturbed_step49_rel_object_x_mm":
                perturbed_rel_x[-1],

            "nominal_step49_rel_object_y_mm":
                nominal_rel_y[-1],
            "perturbed_step49_rel_object_y_mm":
                perturbed_rel_y[-1],

            "nominal_step49_rel_object_z_mm":
                nominal_rel_z[-1],
            "perturbed_step49_rel_object_z_mm":
                perturbed_rel_z[-1],

            "chunk_mean_d_tcp_x_mm":
                mean(dx),
            "chunk_mean_d_tcp_y_mm":
                mean(dy),
            "chunk_mean_d_tcp_z_mm":
                mean(dz),

            "step49_d_tcp_x_mm":
                dx[-1],
            "step49_d_tcp_y_mm":
                dy[-1],
            "step49_d_tcp_z_mm":
                dz[-1],

            "nominal_chunk_mean_signed_xz_tilt_deg":
                mean(
                    nominal_tilt
                ),
            "perturbed_chunk_mean_signed_xz_tilt_deg":
                mean(
                    perturbed_tilt
                ),

            "nominal_step49_signed_xz_tilt_deg":
                nominal_tilt[-1],
            "perturbed_step49_signed_xz_tilt_deg":
                perturbed_tilt[-1],

            "chunk_mean_orientation_response_deg":
                mean(
                    orientation_response
                ),
            "step49_orientation_response_deg":
                orientation_response[-1],

            "nominal_chunk_mean_gripper_target":
                mean(
                    nominal_gripper
                ),
            "perturbed_chunk_mean_gripper_target":
                mean(
                    perturbed_gripper
                ),

            "chunk_mean_gripper_response":
                mean(
                    gripper_response
                ),
            "step49_gripper_response":
                gripper_response[-1],
        }
    )


# ============================================================
# 9. Position/model summary
# ============================================================

summary_fields = [
    "nominal_chunk_mean_rel_object_x_mm",
    "nominal_step49_rel_object_x_mm",
    "perturbed_chunk_mean_rel_object_x_mm",
    "perturbed_step49_rel_object_x_mm",
    "nominal_step49_rel_object_y_mm",
    "perturbed_step49_rel_object_y_mm",
    "nominal_step49_rel_object_z_mm",
    "perturbed_step49_rel_object_z_mm",
    "chunk_mean_d_tcp_x_mm",
    "chunk_mean_d_tcp_y_mm",
    "chunk_mean_d_tcp_z_mm",
    "step49_d_tcp_x_mm",
    "step49_d_tcp_y_mm",
    "step49_d_tcp_z_mm",
    "nominal_step49_signed_xz_tilt_deg",
    "perturbed_step49_signed_xz_tilt_deg",
    "chunk_mean_orientation_response_deg",
    "step49_orientation_response_deg",
    "nominal_chunk_mean_gripper_target",
    "perturbed_chunk_mean_gripper_target",
    "chunk_mean_gripper_response",
    "step49_gripper_response",
]


summary_rows = []

for position in POSITIONS:

    expected_n = (
        14
        if position == "x_m005"
        else 21
    )

    for model_name in MODELS:

        rows = [
            row
            for row in feature_rows
            if (
                row["position_id"]
                == position
                and row["model"]
                == model_name
            )
        ]

        if len(rows) != expected_n:
            raise RuntimeError(
                f"{position}/{model_name}: "
                f"expected {expected_n}, "
                f"got {len(rows)}"
            )

        out = {
            "position_id":
                position,
            "model":
                model_name,
            "stable_pair_units":
                len(rows),
        }

        for field in summary_fields:

            values = [
                float(
                    row[field]
                )
                for row in rows
            ]

            out[
                field + "_mean"
            ] = mean(values)

            out[
                field + "_median"
            ] = median(values)

            out[
                field + "_sd"
            ] = sd(values)

        summary_rows.append(
            out
        )


# ============================================================
# 10. Pair-matched PI05 - SmolVLA model geometry differences
# ============================================================

feature_lookup = {
    (
        int(row["pair_index"]),
        row["model"],
    ):
        row
    for row in feature_rows
}


difference_rows = []

for stable_row in stable_rows:

    pair_index = int(
        stable_row[
            "pair_index"
        ]
    )

    position = stable_row[
        "position_id"
    ]

    smol = feature_lookup[
        (
            pair_index,
            "smolvla",
        )
    ]

    pi = feature_lookup[
        (
            pair_index,
            "pi05",
        )
    ]

    difference_rows.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                position,
            "variation_id":
                stable_row[
                    "variation_id"
                ],
            "noise_seed":
                int(
                    stable_row[
                        "noise_seed"
                    ]
                ),

            "pi05_minus_smol_nominal_step49_rel_x_mm":
                (
                    float(
                        pi[
                            "nominal_step49_rel_object_x_mm"
                        ]
                    )
                    - float(
                        smol[
                            "nominal_step49_rel_object_x_mm"
                        ]
                    )
                ),

            "pi05_minus_smol_perturbed_step49_rel_x_mm":
                (
                    float(
                        pi[
                            "perturbed_step49_rel_object_x_mm"
                        ]
                    )
                    - float(
                        smol[
                            "perturbed_step49_rel_object_x_mm"
                        ]
                    )
                ),

            "pi05_minus_smol_perturbed_step49_rel_y_mm":
                (
                    float(
                        pi[
                            "perturbed_step49_rel_object_y_mm"
                        ]
                    )
                    - float(
                        smol[
                            "perturbed_step49_rel_object_y_mm"
                        ]
                    )
                ),

            "pi05_minus_smol_perturbed_step49_rel_z_mm":
                (
                    float(
                        pi[
                            "perturbed_step49_rel_object_z_mm"
                        ]
                    )
                    - float(
                        smol[
                            "perturbed_step49_rel_object_z_mm"
                        ]
                    )
                ),

            "pi05_minus_smol_perturbed_step49_tilt_deg":
                (
                    float(
                        pi[
                            "perturbed_step49_signed_xz_tilt_deg"
                        ]
                    )
                    - float(
                        smol[
                            "perturbed_step49_signed_xz_tilt_deg"
                        ]
                    )
                ),

            "pi05_minus_smol_chunk_mean_orientation_response_deg":
                (
                    float(
                        pi[
                            "chunk_mean_orientation_response_deg"
                        ]
                    )
                    - float(
                        smol[
                            "chunk_mean_orientation_response_deg"
                        ]
                    )
                ),

            "pi05_minus_smol_perturbed_chunk_mean_gripper_target":
                (
                    float(
                        pi[
                            "perturbed_chunk_mean_gripper_target"
                        ]
                    )
                    - float(
                        smol[
                            "perturbed_chunk_mean_gripper_target"
                        ]
                    )
                ),

            "pi05_minus_smol_chunk_mean_gripper_response":
                (
                    float(
                        pi[
                            "chunk_mean_gripper_response"
                        ]
                    )
                    - float(
                        smol[
                            "chunk_mean_gripper_response"
                        ]
                    )
                ),
        }
    )


difference_summary_rows = []

difference_fields = [
    field
    for field in difference_rows[0]
    if field.startswith(
        "pi05_minus_smol_"
    )
]

for position in POSITIONS:

    rows = [
        row
        for row in difference_rows
        if row[
            "position_id"
        ] == position
    ]

    out = {
        "position_id":
            position,
        "stable_pair_units":
            len(rows),
    }

    for field in difference_fields:

        values = [
            float(
                row[field]
            )
            for row in rows
        ]

        out[
            field + "_mean"
        ] = mean(values)

        out[
            field + "_median"
        ] = median(values)

        out[
            field + "_positive_count"
        ] = sum(
            value > 0
            for value in values
        )

        out[
            field + "_negative_count"
        ] = sum(
            value < 0
            for value in values
        )

    difference_summary_rows.append(
        out
    )


# ============================================================
# 11. Write after all validations pass
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=False,
)


write_csv(
    OUT
    / "stable_initial_chunk_geometry_steps.csv",
    list(
        step_rows[0].keys()
    ),
    step_rows,
)


write_csv(
    OUT
    / "stable_pair_initial_chunk_features.csv",
    list(
        feature_rows[0].keys()
    ),
    feature_rows,
)


write_csv(
    OUT
    / "stable_initial_chunk_geometry_summary.csv",
    list(
        summary_rows[0].keys()
    ),
    summary_rows,
)


write_csv(
    OUT
    / "stable_pair_model_geometry_differences.csv",
    list(
        difference_rows[0].keys()
    ),
    difference_rows,
)


write_csv(
    OUT
    / "stable_model_geometry_difference_summary.csv",
    list(
        difference_summary_rows[0].keys()
    ),
    difference_summary_rows,
)


summary = {
    "analysis_id":
        "stable_pair_initial_chunk_geometry_v1",

    "analysis_type":
        "read_only_post_hoc_kinematic_characterization",

    "new_rollouts":
        0,

    "confirmatory_inference":
        False,

    "p_values":
        False,

    "stable_pair_count":
        35,

    "pair_model_units":
        70,

    "action_steps":
        50,

    "step_rows":
        len(step_rows),

    "tcp_site":
        TCP_SITE,

    "local_approach_axis":
        "x",

    "local_pinch_axis":
        "z",

    "configured_grasp_offset_m":
        GRASP_OFFSET_M.tolist(),

    "configured_grasp_tilt_deg":
        GRASP_TILT_DEG,

    "object_z_m":
        OBJECT_Z_M,

    "scene_path":
        str(
            SCENE_PATH.relative_to(
                ROOT
            )
        ),

    "max_position_recompute_error_m":
        max_fk_position_error_m,

    "important_scope_note":
        (
            "The evaluated data are the initial 50-step "
            "action chunk predicted from the initial "
            "observation. They are not the dynamically "
            "realized grasp-phase trajectory."
        ),

    "interpretation_limits": [
        (
            "TCP position and orientation are commanded "
            "kinematic targets obtained by forward "
            "kinematics; no mj_step is executed."
        ),
        (
            "The 35 stable pairs are outcome-selected "
            "post-hoc conditions."
        ),
        (
            "Differences in geometry, orientation, or "
            "gripper targets are descriptive associations "
            "and do not establish a causal mechanism."
        ),
        (
            "Configured final grasp offset is reported "
            "for task context only; initial-chunk targets "
            "are not scored against the final grasp pose."
        ),
    ],
}


(
    OUT / "summary.json"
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
    FROZEN_CART,
    TASK_CONFIG,
    GEN_SCRIPT,
    SCENE_PATH,
    ROBOT_XML,
    ROOT
    / "src/so101_vla_response/ik/"
      "mink_solver.py",
]


with (
    OUT / "source_inputs.sha256"
).open(
    "w",
    encoding="utf-8",
) as f:

    for path in source_paths:

        if not path.is_file():
            raise RuntimeError(
                f"Missing source: {path}"
            )

        f.write(
            f"{sha256(path)}  "
            f"{path.relative_to(ROOT)}\n"
        )


# ============================================================
# 12. Console report
# ============================================================

print(
    "=== DEFINITION ==="
)

print(
    "TCP:",
    TCP_SITE,
)

print(
    "approach axis: local x"
)

print(
    "pinch axis: local z"
)

print(
    "object z:",
    f"{OBJECT_Z_M:.6f} m"
)

print(
    "configured final grasp offset:",
    [
        round(
            float(x) * 1000.0,
            3,
        )
        for x in GRASP_OFFSET_M
    ],
    "mm",
)

print(
    "configured final grasp tilt:",
    f"{GRASP_TILT_DEG:.1f} deg",
)

print(
    "max Cartesian FK recompute error:",
    f"{max_fk_position_error_m:.3e} m",
)


print()
print(
    "=== STABLE INITIAL-CHUNK GEOMETRY SUMMARY ==="
)

for row in summary_rows:

    print(
        f"{row['position_id']:7s} "
        f"{row['model']:8s} "
        f"n={row['stable_pair_units']:2d} "
        f"nom49_relX="
        f"{row['nominal_step49_rel_object_x_mm_mean']:+.2f}mm "
        f"pert49_relX="
        f"{row['perturbed_step49_rel_object_x_mm_mean']:+.2f}mm "
        f"pert49_relY="
        f"{row['perturbed_step49_rel_object_y_mm_mean']:+.2f}mm "
        f"pert49_relZ="
        f"{row['perturbed_step49_rel_object_z_mm_mean']:+.2f}mm "
        f"dY="
        f"{row['chunk_mean_d_tcp_y_mm_mean']:+.3f}mm "
        f"dZ="
        f"{row['chunk_mean_d_tcp_z_mm_mean']:+.3f}mm "
        f"tilt49="
        f"{row['perturbed_step49_signed_xz_tilt_deg_mean']:+.2f}deg "
        f"dR="
        f"{row['chunk_mean_orientation_response_deg_mean']:.3f}deg "
        f"gripR="
        f"{row['chunk_mean_gripper_response_mean']:+.5f}"
    )


print()
print(
    "=== PI05 - SMOLVLA PAIR-MATCHED GEOMETRY ==="
)

for row in difference_summary_rows:

    print(
        f"{row['position_id']}: "
        f"nom49_relX="
        f"{row['pi05_minus_smol_nominal_step49_rel_x_mm_mean']:+.2f}mm "
        f"pert49_relX="
        f"{row['pi05_minus_smol_perturbed_step49_rel_x_mm_mean']:+.2f}mm "
        f"pert49_relY="
        f"{row['pi05_minus_smol_perturbed_step49_rel_y_mm_mean']:+.2f}mm "
        f"pert49_relZ="
        f"{row['pi05_minus_smol_perturbed_step49_rel_z_mm_mean']:+.2f}mm "
        f"tilt="
        f"{row['pi05_minus_smol_perturbed_step49_tilt_deg_mean']:+.2f}deg "
        f"dOrientation="
        f"{row['pi05_minus_smol_chunk_mean_orientation_response_deg_mean']:+.3f}deg "
        f"gripperTarget="
        f"{row['pi05_minus_smol_perturbed_chunk_mean_gripper_target_mean']:+.5f}"
    )


print()
print(
    "STABLE PAIR INITIAL-CHUNK GEOMETRY V1 "
    "READ-ONLY ANALYSIS PASSED"
)
