#!/usr/bin/env python3

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import mujoco
import numpy as np

from so101_vla_response.ik.mink_solver import (
    ARM_JOINT_NAMES,
)


ROOT = Path.cwd()

FORMAL = (
    ROOT
    / "results/pi05_closed_loop_phase_diagnostic_v2/formal"
)

OUT = (
    ROOT
    / "results/pi05_closed_loop_phase_diagnostic_v2/analysis_v1"
)

SCENE = (
    ROOT
    / "assets/robots/so101/"
      "so_arm101_description/mjcf/"
      "top_grasp_scene.xml"
)

TCP_SITE = "gripperframe"

ARM_FIELDS = [
    "command_shoulder_pan",
    "command_shoulder_lift",
    "command_elbow_flex",
    "command_wrist_flex",
    "command_wrist_roll",
]

EXPECTED_CHUNK_LENGTHS = {
    0: 50,
    1: 50,
    2: 50,
    3: 50,
    4: 10,
}


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(csv.DictReader(f))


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


def optional_first_frame(
    rows,
    field,
):
    hits = [
        int(row["frame_index"])
        for row in rows
        if int(row[field]) == 1
    ]

    return (
        min(hits)
        if hits
        else None
    )


# ============================================================
# 1. Load all 105 trials + 22,050 frame rows
# ============================================================

trial_rows = []
trace_rows = []

source_paths = []

for rep in (1, 2, 3):

    rep_dir = (
        FORMAL
        / f"replicate_{rep}"
    )

    trial_path = (
        rep_dir
        / "trial_summary.csv"
    )

    trace_path = (
        rep_dir
        / "frame_trace.csv"
    )

    assert trial_path.is_file()
    assert trace_path.is_file()

    source_paths.extend(
        [
            trial_path,
            trace_path,
        ]
    )

    trials = read_csv(
        trial_path
    )

    trace = read_csv(
        trace_path
    )

    assert len(trials) == 35
    assert len(trace) == 7350

    trial_rows.extend(trials)
    trace_rows.extend(trace)


assert len(trial_rows) == 105
assert len(trace_rows) == 22050


# ============================================================
# 2. Exact schema / identity validation
# ============================================================

required_trace = {
    "replicate_id",
    "pair_index",
    "position_id",
    "variation_id",
    "noise_seed",
    "frame_index",
    "chunk_index",
    "chunk_step",
    "is_chunk_start",

    "tcp_x_before_m",
    "tcp_y_before_m",
    "tcp_z_before_m",

    "tcp_x_after_m",
    "tcp_y_after_m",
    "tcp_z_after_m",

    "object_x_before_m",
    "object_y_before_m",
    "object_z_before_m",

    "object_x_after_m",
    "object_y_after_m",
    "object_z_after_m",

    "tcp_minus_object_x_after_m",
    "tcp_minus_object_y_after_m",
    "tcp_minus_object_z_after_m",

    "command_shoulder_pan",
    "command_shoulder_lift",
    "command_elbow_flex",
    "command_wrist_flex",
    "command_wrist_roll",
    "command_gripper",
    "actual_gripper_joint",

    "moving_jaw_contact",
    "fixed_finger_contact",
    "simultaneous_two_side_contact",
    "object_gripper_contact_count",
    "object_lift_m",
}

missing = (
    required_trace
    - set(trace_rows[0])
)

if missing:
    raise RuntimeError(
        f"Missing trace fields: "
        f"{sorted(missing)}"
    )


trial_lookup = {}

for row in trial_rows:

    key = (
        int(row["replicate_id"]),
        int(row["pair_index"]),
    )

    if key in trial_lookup:
        raise RuntimeError(
            f"Duplicate trial: {key}"
        )

    trial_lookup[key] = row


assert len(trial_lookup) == 105


trace_groups = defaultdict(list)

for row in trace_rows:

    key = (
        int(row["replicate_id"]),
        int(row["pair_index"]),
    )

    trace_groups[key].append(row)


assert set(trace_groups) == set(
    trial_lookup
)


for key, rows in trace_groups.items():

    rows.sort(
        key=lambda row:
            int(row["frame_index"])
    )

    assert len(rows) == 210

    assert [
        int(row["frame_index"])
        for row in rows
    ] == list(range(210))

    starts = [
        int(row["frame_index"])
        for row in rows
        if int(
            row["is_chunk_start"]
        ) == 1
    ]

    assert starts == [
        0,
        50,
        100,
        150,
        200,
    ]


# ============================================================
# 3. Commanded TCP FK
#
# command_* is the applied/clipped physical joint target.
# FK therefore represents the commanded kinematic TCP target,
# NOT the realized TCP.
# ============================================================

model = mujoco.MjModel.from_xml_path(
    str(SCENE)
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
        f"Missing TCP site: {TCP_SITE}"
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
        f"Unexpected joint order: "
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
            f"Missing joint: "
            f"{joint_name}"
        )

    qpos_addresses[
        joint_name
    ] = int(
        model.jnt_qposadr[
            joint_id
        ]
    )


def command_tcp_xyz(row):

    data.qpos[:] = model.qpos0
    data.qvel[:] = 0.0

    values = [
        float(row[field])
        for field in ARM_FIELDS
    ]

    for (
        joint_name,
        value,
    ) in zip(
        ARM_JOINT_NAMES,
        values,
        strict=True,
    ):

        data.qpos[
            qpos_addresses[
                joint_name
            ]
        ] = value

    mujoco.mj_forward(
        model,
        data,
    )

    return (
        data.site_xpos[
            tcp_site_id
        ]
        .copy()
        .astype(np.float64)
    )


# ============================================================
# 4. Trial × chunk features
# ============================================================

chunk_rows = []

event_rows = []


for key in sorted(trace_groups):

    rep, pair_index = key

    rows = trace_groups[key]

    trial = trial_lookup[key]

    position = rows[0][
        "position_id"
    ]

    observed_success = int(
        trial["success"]
    )

    historical_success = int(
        trial[
            "historical_pi05_success"
        ]
    )


    # --------------------------------------------------------
    # Whole-rollout event timing
    # --------------------------------------------------------

    first_any_contact = None

    contact_frames = [
        int(row["frame_index"])
        for row in rows
        if int(
            row[
                "object_gripper_contact_count"
            ]
        ) > 0
    ]

    if contact_frames:
        first_any_contact = min(
            contact_frames
        )

    first_moving = (
        optional_first_frame(
            rows,
            "moving_jaw_contact",
        )
    )

    first_fixed = (
        optional_first_frame(
            rows,
            "fixed_finger_contact",
        )
    )

    first_two_side = (
        optional_first_frame(
            rows,
            "simultaneous_two_side_contact",
        )
    )

    event_rows.append(
        {
            "replicate_id":
                rep,
            "pair_index":
                pair_index,
            "position_id":
                position,
            "variation_id":
                rows[0][
                    "variation_id"
                ],
            "noise_seed":
                int(
                    rows[0][
                        "noise_seed"
                    ]
                ),
            "observed_success":
                observed_success,
            "historical_pi05_success":
                historical_success,
            "historical_label_match":
                int(
                    observed_success
                    == historical_success
                ),
            "first_any_gripper_contact_frame":
                (
                    first_any_contact
                    if first_any_contact
                    is not None
                    else ""
                ),
            "first_moving_jaw_contact_frame":
                (
                    first_moving
                    if first_moving
                    is not None
                    else ""
                ),
            "first_fixed_finger_contact_frame":
                (
                    first_fixed
                    if first_fixed
                    is not None
                    else ""
                ),
            "first_two_side_contact_frame":
                (
                    first_two_side
                    if first_two_side
                    is not None
                    else ""
                ),
            "success_frame":
                trial[
                    "success_frame"
                ],
            "max_lift_mm":
                float(
                    trial[
                        "max_lift_m"
                    ]
                )
                * 1000.0,
        }
    )


    # --------------------------------------------------------
    # Five replanning chunks
    # --------------------------------------------------------

    per_trial_chunks = []

    for chunk_index in range(5):

        chunk = [
            row
            for row in rows
            if int(
                row["chunk_index"]
            ) == chunk_index
        ]

        expected_n = (
            EXPECTED_CHUNK_LENGTHS[
                chunk_index
            ]
        )

        assert len(chunk) == expected_n

        chunk.sort(
            key=lambda row:
                int(
                    row[
                        "frame_index"
                    ]
                )
        )


        command_rel_xyz = []

        command_step_xyz = []

        actual_rel_after_xyz = []

        actual_step_xyz = []


        for row in chunk:

            cmd_tcp = (
                command_tcp_xyz(
                    row
                )
            )

            object_before = np.asarray(
                [
                    float(
                        row[
                            "object_x_before_m"
                        ]
                    ),
                    float(
                        row[
                            "object_y_before_m"
                        ]
                    ),
                    float(
                        row[
                            "object_z_before_m"
                        ]
                    ),
                ],
                dtype=np.float64,
            )

            tcp_before = np.asarray(
                [
                    float(
                        row[
                            "tcp_x_before_m"
                        ]
                    ),
                    float(
                        row[
                            "tcp_y_before_m"
                        ]
                    ),
                    float(
                        row[
                            "tcp_z_before_m"
                        ]
                    ),
                ],
                dtype=np.float64,
            )

            tcp_after = np.asarray(
                [
                    float(
                        row[
                            "tcp_x_after_m"
                        ]
                    ),
                    float(
                        row[
                            "tcp_y_after_m"
                        ]
                    ),
                    float(
                        row[
                            "tcp_z_after_m"
                        ]
                    ),
                ],
                dtype=np.float64,
            )

            object_after = np.asarray(
                [
                    float(
                        row[
                            "object_x_after_m"
                        ]
                    ),
                    float(
                        row[
                            "object_y_after_m"
                        ]
                    ),
                    float(
                        row[
                            "object_z_after_m"
                        ]
                    ),
                ],
                dtype=np.float64,
            )


            command_rel_xyz.append(
                (
                    cmd_tcp
                    - object_before
                )
                * 1000.0
            )

            command_step_xyz.append(
                (
                    cmd_tcp
                    - tcp_before
                )
                * 1000.0
            )

            actual_rel_after_xyz.append(
                (
                    tcp_after
                    - object_after
                )
                * 1000.0
            )

            actual_step_xyz.append(
                (
                    tcp_after
                    - tcp_before
                )
                * 1000.0
            )


        command_rel_xyz = np.asarray(
            command_rel_xyz
        )

        command_step_xyz = np.asarray(
            command_step_xyz
        )

        actual_rel_after_xyz = np.asarray(
            actual_rel_after_xyz
        )

        actual_step_xyz = np.asarray(
            actual_step_xyz
        )


        first = chunk[0]
        last = chunk[-1]

        actual_rel_before_start = (
            np.asarray(
                [
                    float(
                        first[
                            "tcp_x_before_m"
                        ]
                    ),
                    float(
                        first[
                            "tcp_y_before_m"
                        ]
                    ),
                    float(
                        first[
                            "tcp_z_before_m"
                        ]
                    ),
                ]
            )
            - np.asarray(
                [
                    float(
                        first[
                            "object_x_before_m"
                        ]
                    ),
                    float(
                        first[
                            "object_y_before_m"
                        ]
                    ),
                    float(
                        first[
                            "object_z_before_m"
                        ]
                    ),
                ]
            )
        ) * 1000.0


        contact_count = sum(
            int(
                row[
                    "object_gripper_contact_count"
                ]
            ) > 0
            for row in chunk
        )

        moving_count = sum(
            int(
                row[
                    "moving_jaw_contact"
                ]
            )
            for row in chunk
        )

        fixed_count = sum(
            int(
                row[
                    "fixed_finger_contact"
                ]
            )
            for row in chunk
        )

        two_side_count = sum(
            int(
                row[
                    "simultaneous_two_side_contact"
                ]
            )
            for row in chunk
        )


        out = {
            "replicate_id":
                rep,
            "pair_index":
                pair_index,
            "position_id":
                position,
            "variation_id":
                first[
                    "variation_id"
                ],
            "noise_seed":
                int(
                    first[
                        "noise_seed"
                    ]
                ),
            "observed_success":
                observed_success,
            "historical_pi05_success":
                historical_success,
            "chunk_index":
                chunk_index,
            "frame_start":
                int(
                    first[
                        "frame_index"
                    ]
                ),
            "frame_end":
                int(
                    last[
                        "frame_index"
                    ]
                ),
            "frames":
                len(chunk),

            "actual_rel_x_at_chunk_start_mm":
                actual_rel_before_start[0],
            "actual_rel_y_at_chunk_start_mm":
                actual_rel_before_start[1],
            "actual_rel_z_at_chunk_start_mm":
                actual_rel_before_start[2],

            "command_rel_x_first_mm":
                command_rel_xyz[
                    0, 0
                ],
            "command_rel_y_first_mm":
                command_rel_xyz[
                    0, 1
                ],
            "command_rel_z_first_mm":
                command_rel_xyz[
                    0, 2
                ],

            "command_rel_x_mean_mm":
                float(
                    command_rel_xyz[
                        :, 0
                    ].mean()
                ),
            "command_rel_y_mean_mm":
                float(
                    command_rel_xyz[
                        :, 1
                    ].mean()
                ),
            "command_rel_z_mean_mm":
                float(
                    command_rel_xyz[
                        :, 2
                    ].mean()
                ),

            "command_step_x_first_mm":
                command_step_xyz[
                    0, 0
                ],
            "command_step_y_first_mm":
                command_step_xyz[
                    0, 1
                ],
            "command_step_z_first_mm":
                command_step_xyz[
                    0, 2
                ],

            "command_step_x_mean_mm":
                float(
                    command_step_xyz[
                        :, 0
                    ].mean()
                ),
            "command_step_y_mean_mm":
                float(
                    command_step_xyz[
                        :, 1
                    ].mean()
                ),
            "command_step_z_mean_mm":
                float(
                    command_step_xyz[
                        :, 2
                    ].mean()
                ),

            "actual_rel_x_end_mm":
                actual_rel_after_xyz[
                    -1, 0
                ],
            "actual_rel_y_end_mm":
                actual_rel_after_xyz[
                    -1, 1
                ],
            "actual_rel_z_end_mm":
                actual_rel_after_xyz[
                    -1, 2
                ],

            "actual_step_x_mean_mm":
                float(
                    actual_step_xyz[
                        :, 0
                    ].mean()
                ),
            "actual_step_y_mean_mm":
                float(
                    actual_step_xyz[
                        :, 1
                    ].mean()
                ),
            "actual_step_z_mean_mm":
                float(
                    actual_step_xyz[
                        :, 2
                    ].mean()
                ),

            "gripper_command_mean":
                mean(
                    float(
                        row[
                            "command_gripper"
                        ]
                    )
                    for row in chunk
                ),

            "gripper_actual_mean":
                mean(
                    float(
                        row[
                            "actual_gripper_joint"
                        ]
                    )
                    for row in chunk
                ),

            "contact_frame_fraction":
                (
                    contact_count
                    / len(chunk)
                ),
            "moving_contact_frame_fraction":
                (
                    moving_count
                    / len(chunk)
                ),
            "fixed_contact_frame_fraction":
                (
                    fixed_count
                    / len(chunk)
                ),
            "two_side_contact_frame_fraction":
                (
                    two_side_count
                    / len(chunk)
                ),

            "chunk_max_lift_mm":
                max(
                    float(
                        row[
                            "object_lift_m"
                        ]
                    )
                    * 1000.0
                    for row in chunk
                ),

            "chunk_end_lift_mm":
                float(
                    last[
                        "object_lift_m"
                    ]
                )
                * 1000.0,
        }

        per_trial_chunks.append(
            out
        )


    # --------------------------------------------------------
    # Within-trial changes relative to chunk 0 and previous
    # chunk. These are the primary "does behavior change?"
    # descriptors.
    # --------------------------------------------------------

    baseline = per_trial_chunks[0]

    for index, out in enumerate(
        per_trial_chunks
    ):

        out[
            "command_rel_x_mean_delta_vs_chunk0_mm"
        ] = (
            float(
                out[
                    "command_rel_x_mean_mm"
                ]
            )
            - float(
                baseline[
                    "command_rel_x_mean_mm"
                ]
            )
        )

        out[
            "command_rel_x_first_delta_vs_chunk0_mm"
        ] = (
            float(
                out[
                    "command_rel_x_first_mm"
                ]
            )
            - float(
                baseline[
                    "command_rel_x_first_mm"
                ]
            )
        )

        if index == 0:

            out[
                "command_rel_x_mean_delta_vs_previous_chunk_mm"
            ] = 0.0

            out[
                "command_rel_x_first_delta_vs_previous_chunk_mm"
            ] = 0.0

        else:

            previous = (
                per_trial_chunks[
                    index - 1
                ]
            )

            out[
                "command_rel_x_mean_delta_vs_previous_chunk_mm"
            ] = (
                float(
                    out[
                        "command_rel_x_mean_mm"
                    ]
                )
                - float(
                    previous[
                        "command_rel_x_mean_mm"
                    ]
                )
            )

            out[
                "command_rel_x_first_delta_vs_previous_chunk_mm"
            ] = (
                float(
                    out[
                        "command_rel_x_first_mm"
                    ]
                )
                - float(
                    previous[
                        "command_rel_x_first_mm"
                    ]
                )
            )

        chunk_rows.append(
            out
        )


assert len(chunk_rows) == 525
assert len(event_rows) == 105


# ============================================================
# 5. Position × chunk descriptive summary
# ============================================================

metric_fields = [
    "actual_rel_x_at_chunk_start_mm",
    "command_rel_x_first_mm",
    "command_rel_x_mean_mm",
    "command_rel_x_first_delta_vs_chunk0_mm",
    "command_rel_x_mean_delta_vs_chunk0_mm",
    "command_rel_x_first_delta_vs_previous_chunk_mm",
    "command_rel_x_mean_delta_vs_previous_chunk_mm",
    "command_step_x_first_mm",
    "command_step_x_mean_mm",
    "actual_rel_x_end_mm",
    "actual_step_x_mean_mm",
    "command_rel_y_mean_mm",
    "command_rel_z_mean_mm",
    "gripper_command_mean",
    "gripper_actual_mean",
    "contact_frame_fraction",
    "two_side_contact_frame_fraction",
    "chunk_max_lift_mm",
    "chunk_end_lift_mm",
]


position_chunk_rows = []


for position in (
    "x_m005",
    "x_p005",
):

    expected_n = (
        42
        if position == "x_m005"
        else 63
    )

    for chunk_index in range(5):

        rows = [
            row
            for row in chunk_rows
            if (
                row[
                    "position_id"
                ] == position
                and int(
                    row[
                        "chunk_index"
                    ]
                ) == chunk_index
            )
        ]

        assert len(rows) == expected_n

        out = {
            "position_id":
                position,
            "chunk_index":
                chunk_index,
            "trial_units":
                len(rows),
            "observed_successes":
                sum(
                    int(
                        row[
                            "observed_success"
                        ]
                    )
                    for row in rows
                ),
        }

        for field in metric_fields:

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

        position_chunk_rows.append(
            out
        )


# ============================================================
# 6. Secondary outcome-linked summary
#
# Post-hoc descriptive only. Groups are not independent and
# some cells are very small (x_m005 failures=3,
# x_p005 successes=4).
# ============================================================

outcome_chunk_rows = []

for position in (
    "x_m005",
    "x_p005",
):

    for success in (0, 1):

        for chunk_index in range(5):

            rows = [
                row
                for row in chunk_rows
                if (
                    row[
                        "position_id"
                    ] == position
                    and int(
                        row[
                            "observed_success"
                        ]
                    ) == success
                    and int(
                        row[
                            "chunk_index"
                        ]
                    ) == chunk_index
                )
            ]

            if not rows:
                continue

            out = {
                "position_id":
                    position,
                "observed_success":
                    success,
                "chunk_index":
                    chunk_index,
                "trial_units":
                    len(rows),
            }

            for field in metric_fields:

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

            outcome_chunk_rows.append(
                out
            )


# ============================================================
# 7. Event timing summary
# ============================================================

event_summary_rows = []

event_fields = [
    "first_any_gripper_contact_frame",
    "first_moving_jaw_contact_frame",
    "first_fixed_finger_contact_frame",
    "first_two_side_contact_frame",
]


for position in (
    "x_m005",
    "x_p005",
):

    rows = [
        row
        for row in event_rows
        if row[
            "position_id"
        ] == position
    ]

    out = {
        "position_id":
            position,
        "trial_units":
            len(rows),
        "successes":
            sum(
                int(
                    row[
                        "observed_success"
                    ]
                )
                for row in rows
            ),
    }

    for field in event_fields:

        values = [
            int(row[field])
            for row in rows
            if row[field] != ""
        ]

        out[
            field + "_observed_count"
        ] = len(values)

        out[
            field + "_mean"
        ] = (
            mean(values)
            if values
            else ""
        )

        out[
            field + "_median"
        ] = (
            median(values)
            if values
            else ""
        )

    event_summary_rows.append(
        out
    )


# ============================================================
# 8. Write outputs
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=False,
)


write_csv(
    OUT
    / "trial_chunk_features.csv",
    list(
        chunk_rows[0].keys()
    ),
    chunk_rows,
)


write_csv(
    OUT
    / "position_chunk_summary.csv",
    list(
        position_chunk_rows[
            0
        ].keys()
    ),
    position_chunk_rows,
)


write_csv(
    OUT
    / "position_outcome_chunk_summary.csv",
    list(
        outcome_chunk_rows[
            0
        ].keys()
    ),
    outcome_chunk_rows,
)


write_csv(
    OUT
    / "trial_event_summary.csv",
    list(
        event_rows[0].keys()
    ),
    event_rows,
)


write_csv(
    OUT
    / "position_event_summary.csv",
    list(
        event_summary_rows[
            0
        ].keys()
    ),
    event_summary_rows,
)


summary = {
    "analysis_id":
        "pi05_closed_loop_phase_diagnostic_v2_analysis_v1",

    "analysis_type":
        "post_hoc_descriptive_mechanistic_characterization",

    "new_rollouts":
        0,

    "formal_rollouts":
        105,

    "formal_trace_rows":
        22050,

    "chunk_indices":
        [0, 1, 2, 3, 4],

    "chunk_start_frames":
        [0, 50, 100, 150, 200],

    "command_tcp_definition":
        (
            "Forward kinematics of the applied/clipped "
            "five arm joint command at each executed frame."
        ),

    "command_tcp_interpretation":
        (
            "Commanded kinematic TCP target, not realized TCP."
        ),

    "primary_question":
        (
            "Whether PI05 changes its x-directed commanded "
            "behavior across closed-loop replanning chunks."
        ),

    "interpretation_limits": [
        (
            "The 35 source conditions are post-hoc "
            "outcome-selected replay-stable conditions."
        ),
        (
            "Position summaries are descriptive and are "
            "not an independent global performance estimate."
        ),
        (
            "Outcome-linked success/failure summaries are "
            "secondary and contain very small cells."
        ),
        (
            "Changes across chunks are associated with "
            "closed-loop replanning but do not by themselves "
            "establish a causal mechanism for success."
        ),
        (
            "No p-values or confidence intervals are computed."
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


with (
    OUT
    / "source_inputs.sha256"
).open(
    "w",
    encoding="utf-8",
) as f:

    for path in sorted(
        source_paths
        + [
            SCENE,
            ROOT
            / "src/so101_vla_response/"
              "ik/mink_solver.py",
        ]
    ):

        f.write(
            f"{sha256(path)}  "
            f"{path.relative_to(ROOT)}\n"
        )


# ============================================================
# 9. Console report
# ============================================================

print()
print(
    "=== PI05 POSITION x CHUNK SUMMARY ==="
)

for row in position_chunk_rows:

    print(
        f"{row['position_id']:7s} "
        f"chunk={row['chunk_index']} "
        f"n={row['trial_units']:2d} "
        f"cmdRelX="
        f"{row['command_rel_x_mean_mm_mean']:+7.2f}mm "
        f"dVs0="
        f"{row['command_rel_x_mean_delta_vs_chunk0_mm_mean']:+7.2f}mm "
        f"dPrev="
        f"{row['command_rel_x_mean_delta_vs_previous_chunk_mm_mean']:+7.2f}mm "
        f"cmdStepX="
        f"{row['command_step_x_mean_mm_mean']:+6.2f}mm "
        f"actualEndX="
        f"{row['actual_rel_x_end_mm_mean']:+7.2f}mm "
        f"contact="
        f"{row['contact_frame_fraction_mean']:.2f} "
        f"twoSide="
        f"{row['two_side_contact_frame_fraction_mean']:.2f} "
        f"liftMax="
        f"{row['chunk_max_lift_mm_mean']:+6.1f}mm"
    )


print()
print(
    "=== CONTACT TIMING SUMMARY ==="
)

for row in event_summary_rows:

    print(
        f"{row['position_id']:7s} "
        f"success="
        f"{row['successes']}/"
        f"{row['trial_units']} "
        f"firstContactMedian="
        f"{row['first_any_gripper_contact_frame_median']} "
        f"firstTwoSideMedian="
        f"{row['first_two_side_contact_frame_median']}"
    )


print()
print(
    "=== SECONDARY SUCCESS / FAILURE CHUNK-X ==="
)

for row in outcome_chunk_rows:

    print(
        f"{row['position_id']:7s} "
        f"success={row['observed_success']} "
        f"chunk={row['chunk_index']} "
        f"n={row['trial_units']:2d} "
        f"cmdRelX="
        f"{row['command_rel_x_mean_mm_mean']:+7.2f}mm "
        f"dVs0="
        f"{row['command_rel_x_mean_delta_vs_chunk0_mm_mean']:+7.2f}mm "
        f"actualEndX="
        f"{row['actual_rel_x_end_mm_mean']:+7.2f}mm"
    )


print()
print(
    "PI05 CLOSED-LOOP PHASE DIAGNOSTIC V2 "
    "ANALYSIS V1 PASSED"
)
