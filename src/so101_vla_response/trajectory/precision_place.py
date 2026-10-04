from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from so101_vla_response.ik import SO101MinkIK


@dataclass(frozen=True)
class PrecisionPlaceTrajectory:
    arm_qpos: np.ndarray
    gripper_close_fraction: np.ndarray
    rate_hz: float
    source_frame_count: int
    transport_frames: int
    descent_frames: int
    release_frames: int
    retract_frames: int
    settle_frames: int

    @property
    def frame_count(self) -> int:
        return int(self.arm_qpos.shape[0])


def smoothstep(
    tau: np.ndarray,
) -> np.ndarray:
    return tau * tau * (3.0 - 2.0 * tau)


def interpolate_segment(
    start: np.ndarray,
    end: np.ndarray,
    frame_count: int,
) -> np.ndarray:
    if frame_count <= 0:
        raise ValueError("frame_count must be positive.")

    tau = np.linspace(
        0.0,
        1.0,
        frame_count + 1,
        dtype=float,
    )[1:]

    s = smoothstep(tau)[:, None]

    return start[None, :] + s * (end[None, :] - start[None, :])


def allocate_frames(
    waypoints: list[np.ndarray],
    total_frames: int,
    minimum_frames: int = 3,
) -> list[int]:
    segment_count = len(waypoints) - 1

    if segment_count <= 0:
        return []

    minimum_total = segment_count * minimum_frames

    if total_frames < minimum_total:
        raise ValueError("Not enough frames for segments.")

    changes = np.asarray(
        [
            float(np.max(np.abs(waypoints[index + 1] - waypoints[index])))
            for index in range(segment_count)
        ],
        dtype=float,
    )

    counts = np.full(
        segment_count,
        minimum_frames,
        dtype=int,
    )

    remaining = total_frames - minimum_total

    if remaining == 0:
        return counts.tolist()

    if float(changes.sum()) <= 1e-12:
        weights = np.full(
            segment_count,
            1.0 / segment_count,
        )
    else:
        weights = changes / changes.sum()

    raw = weights * remaining

    extra = np.floor(raw).astype(int)

    counts += extra

    leftover = total_frames - int(counts.sum())

    order = np.argsort(-(raw - extra))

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


def build_precision_place_trajectory(
    *,
    model: mujoco.MjModel,
    initial_qpos: np.ndarray,
    source_center: np.ndarray,
    command_center: np.ndarray,
    pick_task: dict[str, Any],
    placement_task: dict[str, Any],
    physics: Any,
    screen: Any,
    pre_grasp_z_offset_m: float = 0.0,
) -> PrecisionPlaceTrajectory:
    source_trajectory = physics.build_waypoint_trajectory(
        model=model,
        initial_qpos=initial_qpos,
        object_position=source_center,
        task=pick_task,
        pre_grasp_z_offset_m=float(pre_grasp_z_offset_m),
    )

    rate_hz = float(source_trajectory.rate_hz)

    if not math.isclose(
        rate_hz,
        30.0,
    ):
        raise RuntimeError(f"Precision-place smoke trajectory expects 30 Hz, got {rate_hz}.")

    tcp = pick_task["tcp"]

    local_axis = screen.LOCAL_AXES[tcp["approach_axis"]["local_axis"]]

    pinch_config = tcp["pinch_axis"]

    solver = SO101MinkIK(
        model=model,
        tcp_site=tcp["site"],
        local_approach_axis=local_axis,
        local_pinch_axis=np.asarray(
            [0.0, 0.0, 1.0],
            dtype=float,
        ),
        pinch_cost=float(pinch_config["cost"]),
    )

    source_lift_qpos = screen.solve_source_lift_end(
        solver=solver,
        initial_qpos=initial_qpos,
        object_center=source_center,
        task=pick_task,
    )

    lift_definitions = pick_task["trajectory"]["lift_waypoints"]

    targets = tcp["targets"]

    tilt_reference = tcp["approach_axis"]["tilt_reference"]

    tilt_toward = tcp["approach_axis"]["tilt_toward"]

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
        for phase in reversed(lift_definitions[:-1])
    )

    placement_phases.append(
        (
            "place",
            targets["grasp"],
        )
    )

    full_qpos = source_lift_qpos.copy()

    target_arm_waypoints = [source_trajectory.arm_qpos[-1].copy()]

    for (
        phase_name,
        phase,
    ) in placement_phases:
        result = screen.solve_phase(
            solver=solver,
            qpos=full_qpos,
            object_center=command_center,
            phase=phase,
            tilt_reference=(tilt_reference),
            tilt_toward=(tilt_toward),
            use_pinch=True,
        )

        if not result.reached:
            raise RuntimeError(f"Precision placement IK failed at {phase_name}.")

        target_arm_waypoints.append(
            physics.extract_arm_qpos(
                model,
                result.qpos,
            )
        )

        full_qpos = result.qpos.copy()

    source_lift_arm = target_arm_waypoints[0]

    target_lift_arm = target_arm_waypoints[1]

    target_descent_waypoints = target_arm_waypoints[1:]

    target_retract_waypoints = list(reversed(target_descent_waypoints))

    stability_duration_s = float(placement_task["success"]["stability"]["duration_s"])

    transport_frames = 30
    descent_frames = 45
    release_frames = 15
    retract_frames = 45

    settle_frames = math.ceil(stability_duration_s * rate_hz) + 1

    transport_arm = interpolate_segment(
        source_lift_arm,
        target_lift_arm,
        transport_frames,
    )

    descent_arm = interpolate_corridor(
        target_descent_waypoints,
        descent_frames,
    )

    place_arm = target_descent_waypoints[-1]

    release_arm = np.repeat(
        place_arm[None, :],
        release_frames,
        axis=0,
    )

    retract_arm = interpolate_corridor(
        target_retract_waypoints,
        retract_frames,
    )

    final_arm = target_retract_waypoints[-1]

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

    source_close = np.asarray(
        source_trajectory.gripper_close_fraction,
        dtype=float,
    )

    closed_hold = np.ones(
        transport_frames + descent_frames,
        dtype=float,
    )

    release_open_fraction = 1.0 - smoothstep(
        np.linspace(
            0.0,
            1.0,
            release_frames,
            dtype=float,
        )
    )

    open_hold = np.zeros(
        retract_frames + settle_frames,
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

    if arm_qpos.shape[0] != close_fraction.shape[0]:
        raise RuntimeError("Arm/gripper trajectory length mismatch.")

    return PrecisionPlaceTrajectory(
        arm_qpos=arm_qpos,
        gripper_close_fraction=(close_fraction),
        rate_hz=rate_hz,
        source_frame_count=int(source_trajectory.frame_count),
        transport_frames=transport_frames,
        descent_frames=descent_frames,
        release_frames=release_frames,
        retract_frames=retract_frames,
        settle_frames=settle_frames,
    )
