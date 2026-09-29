"""Shared helpers for PI05 closed-loop phase diagnostic v2."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np


ACTION_NAMES = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
)


TRACE_FIELDS = [
    "model",
    "position_id",
    "variation_id",
    "noise_seed",
    "object_x_m",
    "object_y_m",
    "frame_index",
    "simulation_time_before_s",
    "simulation_time_s",
    "physics_step_count_after",
    "chunk_index",
    "chunk_step",
]

for action_name in ACTION_NAMES:
    TRACE_FIELDS.extend(
        [
            f"postprocessed_{action_name}",
            f"applied_{action_name}",
            f"clip_{action_name}",
            f"qpos_before_{action_name}",
            f"qpos_after_{action_name}",
            f"qvel_after_{action_name}",
        ]
    )

TRACE_FIELDS.extend(
    [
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
        "object_lift_m",
        "consecutive_hold_frames",
        "maximum_hold_frames",
        "success_at_frame",
        "success_reached_after",
        "target_robot_contact_count_after",
        "target_robot_contact_count_max_within_frame",
    ]
)



TRACE_FIELDS.extend(
    [
        "replicate_id",
        "pair_index",
        "is_chunk_start",
        "command_shoulder_pan",
        "command_shoulder_lift",
        "command_elbow_flex",
        "command_wrist_flex",
        "command_wrist_roll",
        "command_gripper",
        "actual_gripper_joint",
        "object_gripper_contact_count",
        "moving_jaw_contact",
        "fixed_finger_contact",
        "simultaneous_two_side_contact",
    ]
)

def position_id_from_x(
    object_x: float,
) -> str:
    if math.isclose(
        float(object_x),
        0.235,
        abs_tol=1e-12,
    ):
        return "x_m005"

    if math.isclose(
        float(object_x),
        0.245,
        abs_tol=1e-12,
    ):
        return "x_p005"

    raise RuntimeError(
        "Trace diagnostic v1 only allows "
        f"x=0.235 or x=0.245, got {object_x}"
    )


def load_pair_manifest(
    path: Path,
    *,
    replicate_id: int,
) -> dict:
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    required = {
        "trial_index",
        "replicate_id",
        "pair_index",
        "position_id",
        "object_x_m",
        "object_y_m",
        "variation_id",
        "noise_seed",
        "replay_stability_group",
        "historical_pi05_success",
    }

    if not rows:
        raise RuntimeError(
            "V2 trial manifest is empty."
        )

    missing = (
        required
        - set(rows[0])
    )

    if missing:
        raise RuntimeError(
            "V2 trial manifest missing columns: "
            f"{sorted(missing)}"
        )

    if len(rows) != 105:
        raise RuntimeError(
            "Expected 105 V2 manifest rows, "
            f"got {len(rows)}"
        )

    replicate_rows = [
        row
        for row in rows
        if int(
            row["replicate_id"]
        ) == int(replicate_id)
    ]

    if len(replicate_rows) != 35:
        raise RuntimeError(
            f"Expected 35 rows for replicate "
            f"{replicate_id}, "
            f"got {len(replicate_rows)}"
        )

    selected = {}

    for row in replicate_rows:
        key = (
            row["position_id"],
            row["variation_id"],
            int(row["noise_seed"]),
        )

        if key in selected:
            raise RuntimeError(
                f"Duplicate pair key within "
                f"replicate {replicate_id}: "
                f"{key}"
            )

        selected[key] = {
            "trial_index":
                int(
                    row["trial_index"]
                ),
            "replicate_id":
                int(
                    row["replicate_id"]
                ),
            "pair_index":
                int(
                    row["pair_index"]
                ),
            "replay_stability_group":
                row[
                    "replay_stability_group"
                ],
            "historical_pi05_success":
                bool(
                    int(
                        row[
                            "historical_pi05_success"
                        ]
                    )
                ),
            "object_x_m":
                float(
                    row["object_x_m"]
                ),
            "object_y_m":
                float(
                    row["object_y_m"]
                ),
        }

    counts = {
        "x_m005": 0,
        "x_p005": 0,
    }

    for (
        position_id,
        _variation_id,
        _noise_seed,
    ) in selected:
        if position_id not in counts:
            raise RuntimeError(
                f"Unexpected position_id: "
                f"{position_id}"
            )

        counts[position_id] += 1

    if counts != {
        "x_m005": 14,
        "x_p005": 21,
    }:
        raise RuntimeError(
            "Unexpected V2 position counts: "
            f"{counts}"
        )

    return selected



def append_trace_rows(
    path: Path,
    rows: list[dict],
) -> None:
    if len(rows) != 210:
        raise RuntimeError(
            "Expected 210 trace rows, "
            f"got {len(rows)}"
        )

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_header = (
        not path.exists()
        or path.stat().st_size == 0
    )

    with path.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=TRACE_FIELDS,
            lineterminator="\n",
        )

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def _subtree_body_ids(
    model: mujoco.MjModel,
    root_body_id: int,
) -> set[int]:
    body_ids = set()

    for body_id in range(
        model.nbody
    ):
        current = int(body_id)

        while current != 0:
            if current == root_body_id:
                body_ids.add(
                    int(body_id)
                )
                break

            current = int(
                model.body_parentid[
                    current
                ]
            )

    return body_ids


def _geom_ids_for_bodies(
    model: mujoco.MjModel,
    body_ids: set[int],
) -> set[int]:
    return {
        geom_id
        for geom_id in range(
            model.ngeom
        )
        if int(
            model.geom_bodyid[
                geom_id
            ]
        )
        in body_ids
    }


@dataclass
class TraceContext:
    model: mujoco.MjModel
    data: mujoco.MjData
    object_site_id: int
    tcp_site_id: int
    qpos_addresses: tuple[int, ...]
    dof_addresses: tuple[int, ...]
    object_geoms: set[int]
    robot_geoms: set[int]
    moving_geoms: set[int]
    fixed_geoms: set[int]

    @classmethod
    def build(
        cls,
        *,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        object_site_id: int,
        joint_names: list[str],
    ) -> "TraceContext":
        joint_ids = []

        for joint_name in joint_names:
            joint_id = mujoco.mj_name2id(
                model,
                mujoco.mjtObj.mjOBJ_JOINT,
                joint_name,
            )

            if joint_id < 0:
                raise RuntimeError(
                    f"Joint not found: {joint_name}"
                )

            joint_ids.append(
                int(joint_id)
            )

        if len(joint_ids) != 6:
            raise RuntimeError(
                "Expected six robot joints."
            )

        qpos_addresses = tuple(
            int(
                model.jnt_qposadr[
                    joint_id
                ]
            )
            for joint_id in joint_ids
        )

        dof_addresses = tuple(
            int(
                model.jnt_dofadr[
                    joint_id
                ]
            )
            for joint_id in joint_ids
        )

        tcp_site_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_SITE,
            "gripperframe",
        )

        if tcp_site_id < 0:
            raise RuntimeError(
                "gripperframe site not found"
            )

        first_joint_body = int(
            model.jnt_bodyid[
                joint_ids[0]
            ]
        )

        robot_root = first_joint_body

        while (
            int(
                model.body_parentid[
                    robot_root
                ]
            )
            != 0
        ):
            robot_root = int(
                model.body_parentid[
                    robot_root
                ]
            )

        object_body = int(
            model.site_bodyid[
                object_site_id
            ]
        )

        robot_bodies = (
            _subtree_body_ids(
                model,
                robot_root,
            )
        )

        object_bodies = (
            _subtree_body_ids(
                model,
                object_body,
            )
        )

        if (
            robot_bodies
            & object_bodies
        ):
            raise RuntimeError(
                "Robot/object body sets overlap."
            )

        robot_geoms = (
            _geom_ids_for_bodies(
                model,
                robot_bodies,
            )
        )

        object_geoms = (
            _geom_ids_for_bodies(
                model,
                object_bodies,
            )
        )

        if not robot_geoms:
            raise RuntimeError(
                "No robot geoms found."
            )

        if not object_geoms:
            raise RuntimeError(
                "No object geoms found."
            )

        jaw_body_id = mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            "jaw_link",
        )

        if jaw_body_id < 0:
            raise RuntimeError(
                "jaw_link body not found"
            )

        jaw_bodies = _subtree_body_ids(
            model,
            int(jaw_body_id),
        )

        moving_geoms = (
            _geom_ids_for_bodies(
                model,
                jaw_bodies,
            )
        )

        fixed_geoms = (
            robot_geoms
            - moving_geoms
        )

        if not moving_geoms:
            raise RuntimeError(
                "No moving-jaw geoms found."
            )

        if not fixed_geoms:
            raise RuntimeError(
                "No fixed-side robot geoms found."
            )

        return cls(
            model=model,
            data=data,
            object_site_id=(
                int(object_site_id)
            ),
            tcp_site_id=(
                int(tcp_site_id)
            ),
            qpos_addresses=(
                qpos_addresses
            ),
            dof_addresses=(
                dof_addresses
            ),
            object_geoms=(
                object_geoms
            ),
            robot_geoms=(
                robot_geoms
            ),
            moving_geoms=(
                moving_geoms
            ),
            fixed_geoms=(
                fixed_geoms
            ),
        )

    def contact_count(
        self,
    ) -> int:
        count = 0

        for contact_index in range(
            self.data.ncon
        ):
            contact = (
                self.data.contact[
                    contact_index
                ]
            )

            geom1 = int(
                contact.geom1
            )

            geom2 = int(
                contact.geom2
            )

            if (
                geom1 in self.object_geoms
                and geom2 in self.robot_geoms
            ):
                count += 1

            elif (
                geom2 in self.object_geoms
                and geom1 in self.robot_geoms
            ):
                count += 1

        return count

    def finger_contact_state(
        self,
    ) -> tuple[int, bool, bool]:
        count = 0
        moving_contact = False
        fixed_contact = False

        for contact_index in range(
            self.data.ncon
        ):
            contact = self.data.contact[
                contact_index
            ]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if geom1 in self.object_geoms:
                other = geom2
            elif geom2 in self.object_geoms:
                other = geom1
            else:
                continue

            if other in self.moving_geoms:
                moving_contact = True
                count += 1
            elif other in self.fixed_geoms:
                fixed_contact = True
                count += 1

        return (
            count,
            moving_contact,
            fixed_contact,
        )


    def qpos(
        self,
    ) -> np.ndarray:
        return np.asarray(
            [
                float(
                    self.data.qpos[
                        address
                    ]
                )
                for address
                in self.qpos_addresses
            ],
            dtype=np.float64,
        )

    def qvel(
        self,
    ) -> np.ndarray:
        return np.asarray(
            [
                float(
                    self.data.qvel[
                        address
                    ]
                )
                for address
                in self.dof_addresses
            ],
            dtype=np.float64,
        )

    def tcp_xyz(
        self,
    ) -> np.ndarray:
        return (
            self.data.site_xpos[
                self.tcp_site_id
            ]
            .copy()
            .astype(np.float64)
        )

    def object_xyz(
        self,
    ) -> np.ndarray:
        return (
            self.data.site_xpos[
                self.object_site_id
            ]
            .copy()
            .astype(np.float64)
        )


def build_trace_row(
    *,
    model_label: str,
    position_id: str,
    variation_id: str,
    noise_seed: int,
    object_x: float,
    object_y: float,
    frame_index: int,
    simulation_time_before: float,
    simulation_time_after: float,
    physics_step_count_after: int,
    chunk_index: int,
    chunk_step: int,
    postprocessed_action: np.ndarray,
    applied_action: np.ndarray,
    clipped_mask: np.ndarray,
    qpos_before: np.ndarray,
    qpos_after: np.ndarray,
    qvel_after: np.ndarray,
    tcp_before: np.ndarray,
    tcp_after: np.ndarray,
    object_before: np.ndarray,
    object_after: np.ndarray,
    object_lift_m: float,
    consecutive_hold_frames: int,
    maximum_hold_frames: int,
    success_frame: int | None,
    contact_after: int,
    contact_max_within_frame: int,
    object_gripper_contact_count: int,
    moving_jaw_contact: bool,
    fixed_finger_contact: bool,
) -> dict:
    row = {
        "model":
            model_label,
        "position_id":
            position_id,
        "variation_id":
            variation_id,
        "noise_seed":
            int(noise_seed),
        "object_x_m":
            float(object_x),
        "object_y_m":
            float(object_y),
        "frame_index":
            int(frame_index),
        "simulation_time_before_s":
            float(
                simulation_time_before
            ),
        "simulation_time_s":
            float(
                simulation_time_after
            ),
        "physics_step_count_after":
            int(
                physics_step_count_after
            ),
        "chunk_index":
            int(chunk_index),
        "chunk_step":
            int(chunk_step),
        "tcp_x_before_m":
            float(tcp_before[0]),
        "tcp_y_before_m":
            float(tcp_before[1]),
        "tcp_z_before_m":
            float(tcp_before[2]),
        "tcp_x_after_m":
            float(tcp_after[0]),
        "tcp_y_after_m":
            float(tcp_after[1]),
        "tcp_z_after_m":
            float(tcp_after[2]),
        "object_x_before_m":
            float(object_before[0]),
        "object_y_before_m":
            float(object_before[1]),
        "object_z_before_m":
            float(object_before[2]),
        "object_x_after_m":
            float(object_after[0]),
        "object_y_after_m":
            float(object_after[1]),
        "object_z_after_m":
            float(object_after[2]),
        "tcp_minus_object_x_after_m":
            float(
                tcp_after[0]
                - object_after[0]
            ),
        "tcp_minus_object_y_after_m":
            float(
                tcp_after[1]
                - object_after[1]
            ),
        "tcp_minus_object_z_after_m":
            float(
                tcp_after[2]
                - object_after[2]
            ),
        "object_lift_m":
            float(object_lift_m),
        "consecutive_hold_frames":
            int(
                consecutive_hold_frames
            ),
        "maximum_hold_frames":
            int(
                maximum_hold_frames
            ),
        "success_at_frame":
            int(
                success_frame
                == frame_index
            ),
        "success_reached_after":
            int(
                success_frame
                is not None
            ),
        "target_robot_contact_count_after":
            int(contact_after),
        "target_robot_contact_count_max_within_frame":
            int(
                contact_max_within_frame
            ),
        "object_gripper_contact_count":
            int(
                object_gripper_contact_count
            ),
        "moving_jaw_contact":
            int(
                bool(
                    moving_jaw_contact
                )
            ),
        "fixed_finger_contact":
            int(
                bool(
                    fixed_finger_contact
                )
            ),
        "simultaneous_two_side_contact":
            int(
                bool(
                    moving_jaw_contact
                    and fixed_finger_contact
                )
            ),
    }

    for index, action_name in enumerate(
        ACTION_NAMES
    ):
        row[
            f"postprocessed_{action_name}"
        ] = float(
            postprocessed_action[index]
        )

        row[
            f"applied_{action_name}"
        ] = float(
            applied_action[index]
        )

        row[
            f"clip_{action_name}"
        ] = int(
            clipped_mask[index]
        )

        row[
            f"qpos_before_{action_name}"
        ] = float(
            qpos_before[index]
        )

        row[
            f"qpos_after_{action_name}"
        ] = float(
            qpos_after[index]
        )

        row[
            f"qvel_after_{action_name}"
        ] = float(
            qvel_after[index]
        )

    return row
