#!/usr/bin/env python3
"""Screen IK-reachable targets for precise object placement."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import mujoco
import numpy as np
import yaml

from so101_vla_response.configuration import (
    ConfigError,
    load_experiment_bundle,
)
from so101_vla_response.ik import SO101MinkIK
from so101_vla_response.simulation import (
    MujocoEnvironment,
    SimulationError,
)


LOCAL_AXES = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
}

WORLD_DIRECTIONS = {
    "world_positive_x": np.array([1.0, 0.0, 0.0]),
    "world_negative_x": np.array([-1.0, 0.0, 0.0]),
    "world_positive_y": np.array([0.0, 1.0, 0.0]),
    "world_negative_y": np.array([0.0, -1.0, 0.0]),
    "world_positive_z": np.array([0.0, 0.0, 1.0]),
    "world_negative_z": np.array([0.0, 0.0, -1.0]),
}


def load_yaml(path: Path) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        data = yaml.safe_load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected YAML mapping: {path}"
        )

    return data


def direction_from_tilt(
    tilt_deg: float,
    reference_name: str,
    toward_name: str,
) -> np.ndarray:
    reference = WORLD_DIRECTIONS[
        reference_name
    ]
    toward = WORLD_DIRECTIONS[
        toward_name
    ]

    if not math.isclose(
        float(np.dot(reference, toward)),
        0.0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            "Tilt reference and toward directions "
            "must be orthogonal."
        )

    angle = math.radians(
        float(tilt_deg)
    )

    direction = (
        math.cos(angle) * reference
        + math.sin(angle) * toward
    )

    return (
        direction
        / np.linalg.norm(direction)
    )


def pinch_direction_from_approach(
    approach_direction: np.ndarray,
) -> np.ndarray:
    approach = np.asarray(
        approach_direction,
        dtype=float,
    )

    approach = (
        approach
        / np.linalg.norm(approach)
    )

    reference = np.array(
        [1.0, 0.0, 0.0],
        dtype=float,
    )

    pinch = (
        reference
        - np.dot(
            reference,
            approach,
        )
        * approach
    )

    norm = float(
        np.linalg.norm(pinch)
    )

    if norm <= 1e-9:
        raise RuntimeError(
            "Could not construct pinch direction."
        )

    return pinch / norm


def solve_phase(
    *,
    solver,
    qpos,
    object_center,
    phase,
    tilt_reference,
    tilt_toward,
    use_pinch,
):
    target_position = (
        object_center
        + np.asarray(
            phase["offset_m"],
            dtype=float,
        )
    )

    target_direction = (
        direction_from_tilt(
            float(
                phase[
                    "approach_tilt_deg"
                ]
            ),
            tilt_reference,
            tilt_toward,
        )
    )

    target_pinch_direction = None

    if use_pinch:
        target_pinch_direction = (
            pinch_direction_from_approach(
                target_direction
            )
        )

    result = solver.solve(
        qpos,
        target_position,
        target_direction,
        target_pinch_direction=(
            target_pinch_direction
        ),
    )

    return result


def solve_source_lift_end(
    *,
    solver,
    initial_qpos,
    object_center,
    task,
):
    tcp = task["tcp"]

    tilt_reference = tcp[
        "approach_axis"
    ]["tilt_reference"]

    tilt_toward = tcp[
        "approach_axis"
    ]["tilt_toward"]

    targets = tcp["targets"]

    lift_definitions = task[
        "trajectory"
    ]["lift_waypoints"]

    lift_by_name = {
        phase["name"]: phase
        for phase in lift_definitions
    }

    qpos = initial_qpos.copy()

    result = solve_phase(
        solver=solver,
        qpos=qpos,
        object_center=object_center,
        phase=targets["pre_grasp"],
        tilt_reference=tilt_reference,
        tilt_toward=tilt_toward,
        use_pinch=False,
    )

    if not result.reached:
        raise RuntimeError(
            "Source pre_grasp IK failed."
        )

    qpos = result.qpos.copy()

    approach_order = task[
        "trajectory"
    ][
        "approach"
    ][
        "waypoint_order"
    ]

    for name in approach_order[:-1]:
        result = solve_phase(
            solver=solver,
            qpos=qpos,
            object_center=object_center,
            phase=lift_by_name[name],
            tilt_reference=tilt_reference,
            tilt_toward=tilt_toward,
            use_pinch=True,
        )

        if not result.reached:
            raise RuntimeError(
                f"Source approach IK failed at {name}."
            )

        qpos = result.qpos.copy()

    result = solve_phase(
        solver=solver,
        qpos=qpos,
        object_center=object_center,
        phase=targets["grasp"],
        tilt_reference=tilt_reference,
        tilt_toward=tilt_toward,
        use_pinch=True,
    )

    if not result.reached:
        raise RuntimeError(
            "Source grasp IK failed."
        )

    qpos = result.qpos.copy()

    for phase in lift_definitions:
        result = solve_phase(
            solver=solver,
            qpos=qpos,
            object_center=object_center,
            phase=phase,
            tilt_reference=tilt_reference,
            tilt_toward=tilt_toward,
            use_pinch=True,
        )

        if not result.reached:
            raise RuntimeError(
                "Source lift IK failed at "
                f"{phase['name']}."
            )

        qpos = result.qpos.copy()

    return qpos


def screen_candidate(
    *,
    solver,
    source_lift_qpos,
    target_center,
    task,
):
    tcp = task["tcp"]

    tilt_reference = tcp[
        "approach_axis"
    ]["tilt_reference"]

    tilt_toward = tcp[
        "approach_axis"
    ]["tilt_toward"]

    lifts = task[
        "trajectory"
    ]["lift_waypoints"]

    targets = tcp["targets"]

    qpos = source_lift_qpos.copy()

    # Transport to the target-side lift_8 pose,
    # then descend the validated lift path in reverse.
    phases = [
        (
            "transport",
            lifts[-1],
        )
    ]

    phases.extend(
        (
            f"descend_{phase['name']}",
            phase,
        )
        for phase in reversed(
            lifts[:-1]
        )
    )

    phases.append(
        (
            "place",
            targets["grasp"],
        )
    )

    max_pos_error = 0.0
    max_axis_error = 0.0
    first_failed_phase = ""

    for phase_name, phase in phases:
        result = solve_phase(
            solver=solver,
            qpos=qpos,
            object_center=target_center,
            phase=phase,
            tilt_reference=tilt_reference,
            tilt_toward=tilt_toward,
            use_pinch=True,
        )

        max_pos_error = max(
            max_pos_error,
            float(
                result.position_error_mm
            ),
        )

        max_axis_error = max(
            max_axis_error,
            float(
                result.axis_error_deg
            ),
        )

        finite = bool(
            np.isfinite(
                result.qpos
            ).all()
        )

        if (
            not result.reached
            or not finite
        ):
            first_failed_phase = (
                phase_name
            )
            break

        qpos = result.qpos.copy()

    return {
        "reached":
            int(
                first_failed_phase == ""
            ),
        "first_failed_phase":
            first_failed_phase,
        "max_position_error_mm":
            max_pos_error,
        "max_axis_error_deg":
            max_axis_error,
    }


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
        "--pick-task-config",
        default=(
            "configs/task/"
            "pick_object.yaml"
        ),
    )

    parser.add_argument(
        "--repo-root",
        default=".",
    )

    # Diagnostic grid only.
    # These are NOT formal experiment conditions.
    parser.add_argument(
        "--dx-m",
        type=float,
        nargs="+",
        default=[
            -0.08,
            -0.04,
            0.0,
            0.04,
            0.08,
        ],
    )

    parser.add_argument(
        "--dy-m",
        type=float,
        nargs="+",
        default=[
            -0.08,
            -0.04,
            0.0,
            0.04,
            0.08,
        ],
    )

    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path(
            "results/"
            "precise_object_placement_workspace_v1/"
            "ik_screen.csv"
        ),
    )

    args = parser.parse_args()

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
            f"Workspace screen failed: {exc}"
        )
        return 1

    task = load_yaml(
        Path(
            args.pick_task_config
        )
    )["task"]

    object_site_id = mujoco.mj_name2id(
        env.model,
        mujoco.mjtObj.mjOBJ_SITE,
        "target_box_center",
    )

    if object_site_id < 0:
        print(
            "Workspace screen failed: "
            "target_box_center not found."
        )
        return 1

    object_center = (
        env.data.site_xpos[
            object_site_id
        ].copy()
    )

    tcp = task["tcp"]

    local_axis = LOCAL_AXES[
        tcp[
            "approach_axis"
        ][
            "local_axis"
        ]
    ]

    pinch = tcp["pinch_axis"]

    if pinch["local_axis"] != "z":
        raise ValueError(
            "Expected local +Z pinch axis."
        )

    if (
        pinch["reference_axis"]
        != "world_positive_x"
    ):
        raise ValueError(
            "Expected world_positive_x "
            "pinch reference."
        )

    solver = SO101MinkIK(
        model=env.model,
        tcp_site=tcp["site"],
        local_approach_axis=local_axis,
        local_pinch_axis=np.array(
            [0.0, 0.0, 1.0],
            dtype=float,
        ),
        pinch_cost=float(
            pinch["cost"]
        ),
    )

    print(
        "source object center:",
        np.round(
            object_center,
            6,
        ),
    )

    source_lift_qpos = (
        solve_source_lift_end(
            solver=solver,
            initial_qpos=(
                env.data.qpos.copy()
            ),
            object_center=object_center,
            task=task,
        )
    )

    print(
        "source pick/lift IK: PASS"
    )
    print()

    rows = []

    for dx_m in args.dx_m:
        for dy_m in args.dy_m:
            target_center = (
                object_center
                + np.asarray(
                    [
                        float(dx_m),
                        float(dy_m),
                        0.0,
                    ],
                    dtype=float,
                )
            )

            result = screen_candidate(
                solver=solver,
                source_lift_qpos=(
                    source_lift_qpos
                ),
                target_center=(
                    target_center
                ),
                task=task,
            )

            row = {
                "dx_m":
                    float(dx_m),
                "dy_m":
                    float(dy_m),
                "target_x_m":
                    float(
                        target_center[0]
                    ),
                "target_y_m":
                    float(
                        target_center[1]
                    ),
                "target_z_m":
                    float(
                        target_center[2]
                    ),
                **result,
            }

            rows.append(row)

            status = (
                "PASS"
                if result["reached"]
                else "FAIL"
            )

            print(
                f"{status} "
                f"dx={dx_m:+.3f} "
                f"dy={dy_m:+.3f} "
                f"target=("
                f"{target_center[0]:.3f}, "
                f"{target_center[1]:.3f}, "
                f"{target_center[2]:.3f}) "
                f"fail="
                f"{result['first_failed_phase'] or '-'} "
                f"max_pos="
                f"{result['max_position_error_mm']:.2f}mm "
                f"max_axis="
                f"{result['max_axis_error_deg']:.2f}deg"
            )

    args.output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with args.output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(
                rows[0].keys()
            ),
        )
        writer.writeheader()
        writer.writerows(rows)

    reachable = sum(
        int(row["reached"])
        for row in rows
    )

    non_control = sum(
        int(
            row["reached"]
            and (
                not math.isclose(
                    row["dx_m"],
                    0.0,
                    abs_tol=1e-12,
                )
                or not math.isclose(
                    row["dy_m"],
                    0.0,
                    abs_tol=1e-12,
                )
            )
        )
        for row in rows
    )

    print()
    print(
        f"reachable: "
        f"{reachable}/{len(rows)}"
    )
    print(
        "reachable non-control targets:",
        non_control,
    )
    print(
        "csv:",
        args.output_csv,
    )

    if non_control == 0:
        print(
            "NO NON-CONTROL TARGET REACHED"
        )
        return 1

    print(
        "PRECISION PLACEMENT "
        "IK WORKSPACE SCREEN PASSED"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
