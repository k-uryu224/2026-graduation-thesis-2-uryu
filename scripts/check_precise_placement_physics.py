#!/usr/bin/env python3
"""Physics diagnostic for precise object placement."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np

from so101_vla_response.configuration import (
    ConfigError,
    load_experiment_bundle,
)
from so101_vla_response.evaluation.placement import (
    PlacementObservation,
    PlacementSpec,
    PlacementSuccessEvaluator,
)
from so101_vla_response.ik import SO101MinkIK
from so101_vla_response.simulation import (
    MujocoEnvironment,
    SimulationError,
)

ROOT = Path(__file__).resolve().parents[1]

GRASP_SCRIPT = (
    ROOT
    / "scripts/check_grasp_physics.py"
)

SCREEN_SCRIPT = (
    ROOT
    / "scripts/screen_precise_placement_workspace.py"
)


def load_script_module(
    name: str,
    path: Path,
):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Could not load {path}"
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[name] = module

    spec.loader.exec_module(
        module
    )

    return module


def smoothstep(
    tau: np.ndarray,
) -> np.ndarray:
    return (
        tau * tau
        * (3.0 - 2.0 * tau)
    )


def interpolate_segment(
    start: np.ndarray,
    end: np.ndarray,
    frame_count: int,
) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError(
            "frame_count must be positive."
        )

    tau = np.linspace(
        0.0,
        1.0,
        frame_count + 1,
        dtype=float,
    )[1:]

    s = smoothstep(tau)[:, None]

    return (
        start[None, :]
        + s
        * (
            end[None, :]
            - start[None, :]
        )
    )


def allocate_frames(
    waypoints: list[np.ndarray],
    total_frames: int,
    minimum_frames: int = 3,
) -> list[int]:
    segment_count = (
        len(waypoints) - 1
    )

    if segment_count <= 0:
        return []

    minimum_total = (
        segment_count
        * minimum_frames
    )

    if total_frames < minimum_total:
        raise ValueError(
            "Not enough frames for segments."
        )

    changes = np.asarray(
        [
            float(
                np.max(
                    np.abs(
                        waypoints[i + 1]
                        - waypoints[i]
                    )
                )
            )
            for i in range(
                segment_count
            )
        ],
        dtype=float,
    )

    remaining = (
        total_frames
        - minimum_total
    )

    counts = np.full(
        segment_count,
        minimum_frames,
        dtype=int,
    )

    if remaining == 0:
        return counts.tolist()

    if float(changes.sum()) <= 1e-12:
        weights = np.full(
            segment_count,
            1.0 / segment_count,
        )
    else:
        weights = (
            changes
            / changes.sum()
        )

    raw = weights * remaining

    extra = np.floor(
        raw
    ).astype(int)

    counts += extra

    leftover = (
        total_frames
        - int(counts.sum())
    )

    order = np.argsort(
        -(raw - extra)
    )

    for index in order[:leftover]:
        counts[index] += 1

    return counts.tolist()


def interpolate_corridor(
    waypoints: list[np.ndarray],
    total_frames: int,
) -> np.ndarray:
    counts = allocate_frames(
        waypoints,
        total_frames,
    )

    segments = []

    for (
        start,
        end,
        count,
    ) in zip(
        waypoints[:-1],
        waypoints[1:],
        counts,
        strict=True,
    ):
        segments.append(
            interpolate_segment(
                start,
                end,
                count,
            )
        )

    return np.concatenate(
        segments,
        axis=0,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
    )

    parser.add_argument(
        "--experiment-config",
        default=(
            "configs/experiment/"
            "response_comparison.yaml"
        ),
    )

    parser.add_argument(
        "--scene-config",
        default=(
            "configs/scene/"
            "top_grasp.yaml"
        ),
    )

    parser.add_argument(
        "--pick-task-config",
        default=(
            "configs/task/"
            "pick_object.yaml"
        ),
    )

    parser.add_argument(
        "--placement-task-config",
        default=(
            "configs/task/"
            "precision_place.yaml"
        ),
    )

    parser.add_argument(
        "--repo-root",
        default=".",
    )

    parser.add_argument(
        "--target-x",
        type=float,
        default=0.280,
    )

    parser.add_argument(
        "--target-y",
        type=float,
        default=0.000,
    )

    parser.add_argument(
        "--command-offset-x",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--command-offset-y",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(
            "results/"
            "precise_object_placement_physics_v1/"
            "candidate_x028.json"
        ),
    )

    args = parser.parse_args()

    physics = load_script_module(
        "existing_grasp_physics",
        GRASP_SCRIPT,
    )

    screen = load_script_module(
        "placement_workspace_screen",
        SCREEN_SCRIPT,
    )

    try:
        bundle = load_experiment_bundle(
            Path(
                args.experiment_config
            )
        )

        env = (
            MujocoEnvironment
            .from_robot_config(
                bundle.section(
                    "robot"
                ).root,
                repo_root=Path(
                    args.repo_root
                ),
            )
        )

        env.reset()

    except (
        ConfigError,
        SimulationError,
    ) as exc:
        print(
            f"Placement diagnostic failed: {exc}"
        )
        return 1

    model = env.model
    data = env.data

    scene = physics.load_yaml(
        Path(
            args.scene_config
        )
    )["scene"]

    task = physics.load_yaml(
        Path(
            args.pick_task_config
        )
    )["task"]

    placement_task = physics.load_yaml(
        Path(
            args.placement_task_config
        )
    )["task"]

    source_center = np.asarray(
        scene[
            "object"
        ][
            "baseline_pose"
        ][
            "position_m"
        ],
        dtype=float,
    )

    target_center = (
        source_center.copy()
    )

    target_center[0] = float(
        args.target_x
    )

    target_center[1] = float(
        args.target_y
    )

    command_center = (
        target_center
        + np.asarray(
            [
                float(
                    args.command_offset_x
                ),
                float(
                    args.command_offset_y
                ),
                0.0,
            ],
            dtype=float,
        )
    )

    object_site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "target_box_center",
    )

    target_box_body_id = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            physics.TARGET_BOX_BODY_NAME,
        )
    )

    gripper_link_body_id = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            physics.GRIPPER_LINK_BODY_NAME,
        )
    )

    jaw_link_body_id = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_BODY,
            physics.JAW_LINK_BODY_NAME,
        )
    )

    if min(
        object_site_id,
        target_box_body_id,
        gripper_link_body_id,
        jaw_link_body_id,
    ) < 0:
        raise RuntimeError(
            "Required MuJoCo object not found."
        )

    object_bodies = (
        physics.descendant_body_ids(
            model,
            target_box_body_id,
        )
    )

    jaw_bodies = (
        physics.descendant_body_ids(
            model,
            jaw_link_body_id,
        )
    )

    gripper_bodies = (
        physics.descendant_body_ids(
            model,
            gripper_link_body_id,
        )
    )

    fixed_gripper_bodies = (
        gripper_bodies
        - jaw_bodies
    )

    object_geoms = (
        physics.object_geom_ids(
            model,
            object_bodies,
        )
    )

    moving_geoms = (
        physics.object_geom_ids(
            model,
            jaw_bodies,
        )
    )

    fixed_geoms = (
        physics.object_geom_ids(
            model,
            fixed_gripper_bodies,
        )
    )

    arm_actuators = (
        physics.arm_actuator_ids(
            model
        )
    )

    gripper_joint_id = (
        mujoco.mj_name2id(
            model,
            mujoco.mjtObj.mjOBJ_JOINT,
            physics.GRIPPER_JOINT_NAME,
        )
    )

    gripper_actuator = (
        physics.actuator_id_for_joint(
            model,
            gripper_joint_id,
        )
    )

    ctrl_range = np.asarray(
        model.actuator_ctrlrange[
            gripper_actuator
        ],
        dtype=float,
    )

    # --------------------------------------------------
    # Automatically identify the already-valid gripper
    # mapping using the existing source-pick physics test.
    # --------------------------------------------------

    mapping_candidates = [
        (
            "low_to_high",
            float(ctrl_range[0]),
            float(ctrl_range[1]),
        ),
        (
            "high_to_low",
            float(ctrl_range[1]),
            float(ctrl_range[0]),
        ),
    ]

    valid_mappings = []

    print(
        "=== source grasp mapping check ==="
    )

    for (
        mapping_name,
        open_ctrl,
        closed_ctrl,
    ) in mapping_candidates:
        result = physics.run_one(
            model=model,
            data=data,
            task=task,
            object_position=source_center,
            object_offset=0.0,
            mapping_name=mapping_name,
            open_ctrl=open_ctrl,
            closed_ctrl=closed_ctrl,
            arm_actuators=arm_actuators,
            gripper_actuator=gripper_actuator,
            object_site_id=object_site_id,
            object_geoms=object_geoms,
            moving_geoms=moving_geoms,
            fixed_geoms=fixed_geoms,
        )

        print(
            mapping_name,
            "success=",
            int(result.success),
            "max_lift_mm=",
            f"{result.max_lift_m * 1000:.1f}",
        )

        if result.success:
            valid_mappings.append(
                (
                    mapping_name,
                    open_ctrl,
                    closed_ctrl,
                )
            )

    if len(valid_mappings) != 1:
        raise RuntimeError(
            "Expected exactly one validated "
            "gripper mapping, got "
            f"{len(valid_mappings)}."
        )

    (
        mapping_name,
        open_ctrl,
        closed_ctrl,
    ) = valid_mappings[0]

    print(
        "selected mapping:",
        mapping_name,
    )

    # --------------------------------------------------
    # Build the already-validated source pick trajectory.
    # --------------------------------------------------

    mujoco.mj_resetData(
        model,
        data,
    )

    initial_qpos = (
        data.qpos.copy()
    )

    physics.set_object_position(
        model,
        initial_qpos,
        source_center,
    )

    gripper_qpos_address = int(
        model.jnt_qposadr[
            gripper_joint_id
        ]
    )

    initial_qpos[
        gripper_qpos_address
    ] = open_ctrl

    source_trajectory = (
        physics.build_waypoint_trajectory(
            model=model,
            initial_qpos=initial_qpos,
            object_position=source_center,
            task=task,
        )
    )

    # --------------------------------------------------
    # Re-solve source lift endpoint as a full qpos,
    # then solve the target-side placement corridor.
    # --------------------------------------------------

    tcp = task["tcp"]

    local_axis = screen.LOCAL_AXES[
        tcp[
            "approach_axis"
        ][
            "local_axis"
        ]
    ]

    pinch_config = tcp[
        "pinch_axis"
    ]

    solver = SO101MinkIK(
        model=model,
        tcp_site=tcp["site"],
        local_approach_axis=local_axis,
        local_pinch_axis=np.asarray(
            [0.0, 0.0, 1.0],
            dtype=float,
        ),
        pinch_cost=float(
            pinch_config["cost"]
        ),
    )

    source_lift_qpos = (
        screen.solve_source_lift_end(
            solver=solver,
            initial_qpos=initial_qpos,
            object_center=source_center,
            task=task,
        )
    )

    lift_definitions = task[
        "trajectory"
    ][
        "lift_waypoints"
    ]

    targets = tcp["targets"]

    tilt_reference = tcp[
        "approach_axis"
    ][
        "tilt_reference"
    ]

    tilt_toward = tcp[
        "approach_axis"
    ][
        "tilt_toward"
    ]

    placement_phases = [
        (
            "transport",
            lift_definitions[-1],
        )
    ]

    placement_phases.extend(
        (
            f"descend_{phase['name']}",
            phase,
        )
        for phase in reversed(
            lift_definitions[:-1]
        )
    )

    placement_phases.append(
        (
            "place",
            targets["grasp"],
        )
    )

    full_qpos = (
        source_lift_qpos.copy()
    )

    target_arm_waypoints = [
        source_trajectory
        .arm_qpos[-1]
        .copy()
    ]

    phase_names = []

    print()
    print(
        "=== target-side IK ==="
    )

    for (
        phase_name,
        phase,
    ) in placement_phases:
        result = screen.solve_phase(
            solver=solver,
            qpos=full_qpos,
            object_center=command_center,
            phase=phase,
            tilt_reference=(
                tilt_reference
            ),
            tilt_toward=(
                tilt_toward
            ),
            use_pinch=True,
        )

        print(
            phase_name,
            "reached=",
            int(result.reached),
            "pos_err_mm=",
            f"{result.position_error_mm:.3f}",
            "axis_err_deg=",
            f"{result.axis_error_deg:.3f}",
        )

        if not result.reached:
            raise RuntimeError(
                f"IK failed at {phase_name}."
            )

        target_arm_waypoints.append(
            physics.extract_arm_qpos(
                model,
                result.qpos,
            )
        )

        phase_names.append(
            phase_name
        )

        full_qpos = (
            result.qpos.copy()
        )

    # Waypoint layout:
    # [source lift8,
    #  target lift8,
    #  target lift7 ... lift1,
    #  target place]
    source_lift_arm = (
        target_arm_waypoints[0]
    )

    target_lift_arm = (
        target_arm_waypoints[1]
    )

    target_descent_waypoints = (
        target_arm_waypoints[1:]
    )

    target_retract_waypoints = list(
        reversed(
            target_descent_waypoints
        )
    )

    placement_success = placement_task[
        "success"
    ]

    placement_spec = PlacementSpec(
        object_footprint_m=tuple(
            float(value)
            for value in placement_success[
                "object_footprint_m"
            ]
        ),
        target_footprint_m=tuple(
            float(value)
            for value in placement_success[
                "target_footprint_m"
            ]
        ),
        stability_duration_s=float(
            placement_success[
                "stability"
            ][
                "duration_s"
            ]
        ),
        yaw_symmetry_deg=float(
            placement_success[
                "yaw_symmetry_deg"
            ]
        ),
        numerical_tolerance_m=float(
            placement_success[
                "containment"
            ][
                "numerical_tolerance_m"
            ]
        ),
    )

    placement_evaluator = (
        PlacementSuccessEvaluator(
            placement_spec
        )
    )

    target_yaw_rad = math.radians(
        float(
            placement_task[
                "target"
            ][
                "yaw_deg"
            ]
        )
    )

    # Diagnostic trajectory timing.
    # The final settle window is derived from the
    # fixed formal stability requirement.
    rate_hz = 30.0

    transport_frames = 30
    descent_frames = 45
    release_frames = 15
    retract_frames = 45

    settle_frames = (
        math.ceil(
            placement_spec.stability_duration_s
            * rate_hz
        )
        + 1
    )

    transport_arm = (
        interpolate_segment(
            source_lift_arm,
            target_lift_arm,
            transport_frames,
        )
    )

    descent_arm = (
        interpolate_corridor(
            target_descent_waypoints,
            descent_frames,
        )
    )

    place_arm = (
        target_descent_waypoints[-1]
    )

    release_arm = np.repeat(
        place_arm[None, :],
        release_frames,
        axis=0,
    )

    retract_arm = (
        interpolate_corridor(
            target_retract_waypoints,
            retract_frames,
        )
    )

    final_arm = (
        target_retract_waypoints[-1]
    )

    settle_arm = np.repeat(
        final_arm[None, :],
        settle_frames,
        axis=0,
    )

    arm_qpos = np.concatenate(
        [
            source_trajectory.arm_qpos,
            transport_arm,
            descent_arm,
            release_arm,
            retract_arm,
            settle_arm,
        ],
        axis=0,
    )

    source_close = (
        source_trajectory
        .gripper_close_fraction
    )

    closed_hold = np.ones(
        transport_frames
        + descent_frames,
        dtype=float,
    )

    # Open smoothly while holding the placement pose.
    release_open_fraction = (
        1.0
        - smoothstep(
            np.linspace(
                0.0,
                1.0,
                release_frames,
                dtype=float,
            )
        )
    )

    open_hold = np.zeros(
        retract_frames
        + settle_frames,
        dtype=float,
    )

    close_fraction = np.concatenate(
        [
            source_close,
            closed_hold,
            release_open_fraction,
            open_hold,
        ]
    )

    if (
        arm_qpos.shape[0]
        != close_fraction.shape[0]
    ):
        raise RuntimeError(
            "Arm/gripper trajectory length mismatch."
        )

    # --------------------------------------------------
    # Execute complete physical trajectory.
    # --------------------------------------------------

    mujoco.mj_resetData(
        model,
        data,
    )

    data.qpos[:] = initial_qpos
    data.qvel[:] = 0.0

    if model.na > 0:
        data.act[:] = 0.0

    data.ctrl[:] = 0.0

    for (
        actuator_id,
        value,
    ) in zip(
        arm_actuators,
        arm_qpos[0],
        strict=True,
    ):
        data.ctrl[
            actuator_id
        ] = value

    data.ctrl[
        gripper_actuator
    ] = open_ctrl

    mujoco.mj_forward(
        model,
        data,
    )

    initial_object_center = (
        data.site_xpos[
            object_site_id
        ].copy()
    )

    object_positions = []
    moving_contact_frames = []
    fixed_contact_frames = []

    physics_dt = float(
        model.opt.timestep
    )

    physics_step_count = 0

    source_frames = int(
        source_trajectory.frame_count
    )

    release_start = (
        source_frames
        + transport_frames
        + descent_frames
    )

    release_end = (
        release_start
        + release_frames
    )

    retract_end = (
        release_end
        + retract_frames
    )

    formal_metrics = None

    for frame_index in range(
        arm_qpos.shape[0]
    ):
        arm_target = (
            arm_qpos[
                frame_index
            ]
        )

        gripper_target = (
            open_ctrl
            + float(
                close_fraction[
                    frame_index
                ]
            )
            * (
                closed_ctrl
                - open_ctrl
            )
        )

        for (
            actuator_id,
            value,
        ) in zip(
            arm_actuators,
            arm_target,
            strict=True,
        ):
            data.ctrl[
                actuator_id
            ] = value

        data.ctrl[
            gripper_actuator
        ] = gripper_target

        target_physics_steps = int(
            round(
                (
                    frame_index + 1
                )
                / rate_hz
                / physics_dt
            )
        )

        frame_moving = False
        frame_fixed = False

        while (
            physics_step_count
            < target_physics_steps
        ):
            mujoco.mj_step(
                model,
                data,
            )

            physics_step_count += 1

            if not (
                np.all(
                    np.isfinite(
                        data.qpos
                    )
                )
                and np.all(
                    np.isfinite(
                        data.qvel
                    )
                )
            ):
                raise RuntimeError(
                    "Simulation became non-finite."
                )

            (
                _,
                moving_contact,
                fixed_contact,
            ) = physics.contact_state(
                data,
                object_geoms=object_geoms,
                moving_geoms=moving_geoms,
                fixed_geoms=fixed_geoms,
            )

            frame_moving = (
                frame_moving
                or moving_contact
            )

            frame_fixed = (
                frame_fixed
                or fixed_contact
            )

        current_object_position = (
            data.site_xpos[
                object_site_id
            ].copy()
        )

        object_positions.append(
            current_object_position
        )

        moving_contact_frames.append(
            frame_moving
        )

        fixed_contact_frames.append(
            frame_fixed
        )

        object_rotation = np.asarray(
            data.xmat[
                target_box_body_id
            ],
            dtype=float,
        ).reshape(3, 3)

        object_yaw_rad = math.atan2(
            float(
                object_rotation[1, 0]
            ),
            float(
                object_rotation[0, 0]
            ),
        )

        frame_released = not (
            frame_moving
            or frame_fixed
        )

        formal_metrics = (
            placement_evaluator.update(
                PlacementObservation(
                    time_s=(
                        float(frame_index + 1)
                        / rate_hz
                    ),
                    object_xy_m=(
                        float(
                            current_object_position[0]
                        ),
                        float(
                            current_object_position[1]
                        ),
                    ),
                    object_yaw_rad=(
                        object_yaw_rad
                    ),
                    target_xy_m=(
                        float(target_center[0]),
                        float(target_center[1]),
                    ),
                    target_yaw_rad=(
                        target_yaw_rad
                    ),
                    released=(
                        frame_released
                    ),
                )
            )
        )

    if formal_metrics is None:
        raise RuntimeError(
            "No placement evaluation frames."
        )

    object_positions = np.asarray(
        object_positions,
        dtype=float,
    )

    final_position = (
        object_positions[-1]
    )

    final_error = (
        final_position
        - target_center
    )

    final_xy_error_mm = (
        float(
            np.linalg.norm(
                final_error[:2]
            )
        )
        * 1000.0
    )

    final_xyz_error_mm = (
        float(
            np.linalg.norm(
                final_error
            )
        )
        * 1000.0
    )

    max_lift_mm = (
        float(
            np.max(
                object_positions[:, 2]
                - initial_object_center[2]
            )
        )
        * 1000.0
    )

    source_pick_lift_mm = (
        float(
            np.max(
                object_positions[
                    :source_frames,
                    2,
                ]
                - initial_object_center[2]
            )
        )
        * 1000.0
    )

    final_settle_positions = (
        object_positions[
            retract_end:
        ]
    )

    if (
        final_settle_positions.shape[0]
        == 0
    ):
        raise RuntimeError(
            "No final settle frames."
        )

    settle_motion_mm = (
        float(
            np.max(
                np.linalg.norm(
                    final_settle_positions
                    - final_settle_positions[-1],
                    axis=1,
                )
            )
        )
        * 1000.0
    )

    final_contact_window = slice(
        max(
            retract_end,
            arm_qpos.shape[0] - 15,
        ),
        arm_qpos.shape[0],
    )

    final_gripper_contact = bool(
        any(
            moving_contact_frames[
                final_contact_window
            ]
        )
        or any(
            fixed_contact_frames[
                final_contact_window
            ]
        )
    )

    source_pick_lift_ok = (
        source_pick_lift_mm
        >= float(
            task["success"][
                "minimum_lift_delta_m"
            ]
        )
        * 1000.0
    )

    released_at_end = (
        not final_gripper_contact
    )

    result = {
        "status":
            "formal_success_criterion_check",
        "benchmark_version":
            placement_task[
                "benchmark"
            ][
                "version"
            ],
        "target_formally_frozen":
            bool(
                placement_task[
                    "benchmark"
                ][
                    "frozen"
                ]
            ),
        "gripper_mapping":
            mapping_name,
        "source_object_center_m":
            initial_object_center.tolist(),
        "candidate_target_center_m":
            target_center.tolist(),
        "commanded_placement_reference_m":
            command_center.tolist(),
        "command_offset_m":
            [
                float(
                    args.command_offset_x
                ),
                float(
                    args.command_offset_y
                ),
                0.0,
            ],
        "final_object_center_m":
            final_position.tolist(),
        "final_xy_error_mm":
            final_xy_error_mm,
        "final_xyz_error_mm":
            final_xyz_error_mm,
        "final_z_error_mm":
            float(
                final_error[2]
                * 1000.0
            ),
        "max_lift_mm":
            max_lift_mm,
        "source_pick_lift_mm":
            source_pick_lift_mm,
        "source_pick_lift_ok":
            bool(
                source_pick_lift_ok
            ),
        "released_at_end":
            bool(
                released_at_end
            ),
        "final_gripper_contact":
            bool(
                final_gripper_contact
            ),
        "settle_motion_mm":
            settle_motion_mm,
        "formal_success": {
            "criterion":
                "contained_and_released_and_stable",
            "stability_required_s":
                placement_spec.stability_duration_s,
            "object_footprint_m":
                list(
                    placement_spec.object_footprint_m
                ),
            "target_footprint_m":
                list(
                    placement_spec.target_footprint_m
                ),
            **formal_metrics.to_dict(),
        },
        "frames": {
            "source_pick":
                source_frames,
            "transport":
                transport_frames,
            "descent":
                descent_frames,
            "release":
                release_frames,
            "retract":
                retract_frames,
            "settle":
                settle_frames,
            "total":
                int(
                    arm_qpos.shape[0]
                ),
        },
        "diagnostic_timing_note":
            (
                "Scripted motion timing remains diagnostic; "
                "target geometry and formal success criterion "
                "are frozen before policy evaluation."
            ),
    }

    args.output_json.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    args.output_json.write_text(
        json.dumps(
            result,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== placement physics diagnostic ==="
    )

    print(
        "target:",
        np.round(
            target_center,
            6,
        ),
    )

    print(
        "command reference:",
        np.round(
            command_center,
            6,
        ),
    )

    print(
        "final object:",
        np.round(
            final_position,
            6,
        ),
    )

    print(
        "source pick lift:",
        f"{source_pick_lift_mm:.1f} mm",
        "OK="
        f"{int(source_pick_lift_ok)}",
    )

    print(
        "final XY error:",
        f"{final_xy_error_mm:.2f} mm",
    )

    print(
        "final XYZ error:",
        f"{final_xyz_error_mm:.2f} mm",
    )

    print(
        "settle motion:",
        f"{settle_motion_mm:.2f} mm",
    )

    print(
        "released at end:",
        int(released_at_end),
    )

    print(
        "formal contained:",
        int(
            formal_metrics.contained
        ),
    )

    print(
        "formal released:",
        int(
            formal_metrics.released
        ),
    )

    print(
        "formal stable:",
        int(
            formal_metrics.stable
        ),
        "duration=",
        f"{formal_metrics.stable_duration_s:.3f} s",
    )

    print(
        "formal yaw error:",
        f"{formal_metrics.final_yaw_error_deg:.3f} deg",
    )

    print(
        "FORMAL SUCCESS:",
        int(
            formal_metrics.success
        ),
    )

    print(
        "output:",
        args.output_json,
    )

    if (
        not source_pick_lift_ok
        or not released_at_end
        or not formal_metrics.success
    ):
        print(
            "PHYSICS DIAGNOSTIC FAILED"
        )
        return 1

    print(
        "PHYSICS DIAGNOSTIC COMPLETED"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
