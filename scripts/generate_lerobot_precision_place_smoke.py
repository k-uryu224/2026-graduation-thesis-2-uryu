#!/usr/bin/env python3
"""Generate one validated precision-placement LeRobot episode."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault(
    "MUJOCO_GL",
    "egl",
)

os.environ.setdefault(
    "PYOPENGL_PLATFORM",
    "egl",
)

import mujoco
import numpy as np
import yaml
from lerobot.datasets.lerobot_dataset import (
    LeRobotDataset,
)

from so101_vla_response.benchmark.tasks.factory import (
    build_task_adapter,
)
from so101_vla_response.dataset import (
    build_lerobot_features,
    load_lerobot_dataset_config,
)
from so101_vla_response.trajectory.precision_place import (
    build_precision_place_trajectory,
)

ROOT = Path(__file__).resolve().parents[1]

SCENE_PATH = ROOT / ("assets/robots/so101/so_arm101_description/mjcf/precision_place_scene.xml")

SCENE_CONFIG_PATH = ROOT / ("configs/scene/top_grasp.yaml")

PICK_TASK_PATH = ROOT / ("configs/task/pick_object.yaml")

PLACEMENT_TASK_PATH = ROOT / ("configs/task/precision_place.yaml")

DATASET_CONFIG_PATH = ROOT / ("configs/dataset/so101_precision_place_top_wrist.yaml")

PHYSICS_CHECK_PATH = ROOT / ("scripts/check_grasp_physics.py")

SCREEN_PATH = ROOT / ("scripts/screen_precise_placement_workspace.py")

DEFAULT_OUTPUT_ROOT = ROOT / ("results/lerobot_datasets/so101_precision_place_smoke_1ep")

DEFAULT_REPO_ID = "local/so101_precision_place_smoke_1ep"

COMMAND_OFFSET_X_M = 0.012
COMMAND_OFFSET_Y_M = 0.0

OPEN_CTRL = 1.0
CLOSED_CTRL = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )

    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--offsamples",
        type=int,
        default=None,
    )

    return parser.parse_args()


def load_script_module(
    name: str,
    path: Path,
) -> Any:
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def load_yaml_task(
    path: Path,
) -> dict[str, Any]:
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)["task"]


def actuator_id(
    model: mujoco.MjModel,
    name: str,
) -> int:
    result = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_ACTUATOR,
        name,
    )

    if result < 0:
        raise RuntimeError(f"Actuator not found: {name}")

    return int(result)


def qpos_address(
    model: mujoco.MjModel,
    joint_name: str,
) -> int:
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        joint_name,
    )

    if joint_id < 0:
        raise RuntimeError(f"Joint not found: {joint_name}")

    return int(model.jnt_qposadr[joint_id])


def get_state(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_names: list[str],
) -> np.ndarray:
    return np.asarray(
        [
            float(
                data.qpos[
                    qpos_address(
                        model,
                        joint_name,
                    )
                ]
            )
            for joint_name in joint_names
        ],
        dtype=np.float32,
    )


def required_id(
    model: mujoco.MjModel,
    object_type: mujoco.mjtObj,
    name: str,
) -> int:
    result = mujoco.mj_name2id(
        model,
        object_type,
        name,
    )

    if result < 0:
        raise RuntimeError(f"MuJoCo object not found: {name}")

    return int(result)


def main() -> None:
    args = parse_args()

    if args.output_root.exists():
        if not args.overwrite:
            raise SystemExit(
                "Output already exists:\n"
                f"{args.output_root}\n\n"
                "Use --overwrite to regenerate "
                "the smoke dataset."
            )

        shutil.rmtree(args.output_root)

    physics = load_script_module(
        "precision_place_smoke_physics",
        PHYSICS_CHECK_PATH,
    )

    screen = load_script_module(
        "precision_place_smoke_screen",
        SCREEN_PATH,
    )

    pick_task = load_yaml_task(PICK_TASK_PATH)

    placement_task = load_yaml_task(PLACEMENT_TASK_PATH)

    with SCENE_CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:
        scene_config = yaml.safe_load(f)["scene"]

    dataset_config = load_lerobot_dataset_config(DATASET_CONFIG_PATH)

    features = build_lerobot_features(dataset_config)

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))

    if args.offsamples is not None:
        model.vis.quality.offsamples = int(args.offsamples)

    render_offsamples = int(model.vis.quality.offsamples)

    data = mujoco.MjData(model)

    source_center = np.asarray(
        scene_config["object"]["baseline_pose"]["position_m"],
        dtype=float,
    )

    target_center = np.asarray(
        placement_task["target"]["center_m"],
        dtype=float,
    )

    command_center = target_center + np.asarray(
        [
            COMMAND_OFFSET_X_M,
            COMMAND_OFFSET_Y_M,
            0.0,
        ],
        dtype=float,
    )

    arm_actuators = [
        actuator_id(
            model,
            name,
        )
        for name in physics.ARM_JOINT_NAMES
    ]

    gripper_actuator = actuator_id(
        model,
        physics.GRIPPER_JOINT_NAME,
    )

    object_site_id = required_id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "target_box_center",
    )

    object_body_id = required_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        physics.TARGET_BOX_BODY_NAME,
    )

    gripper_body_id = required_id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        physics.GRIPPER_LINK_BODY_NAME,
    )

    object_bodies = physics.descendant_body_ids(
        model,
        object_body_id,
    )

    gripper_bodies = physics.descendant_body_ids(
        model,
        gripper_body_id,
    )

    object_geom_ids = physics.object_geom_ids(
        model,
        object_bodies,
    )

    gripper_geom_ids = physics.object_geom_ids(
        model,
        gripper_bodies,
    )

    mujoco.mj_resetData(
        model,
        data,
    )

    initial_qpos = data.qpos.copy()

    physics.set_object_position(
        model,
        initial_qpos,
        source_center,
    )

    initial_qpos[
        qpos_address(
            model,
            physics.GRIPPER_JOINT_NAME,
        )
    ] = OPEN_CTRL

    trajectory = build_precision_place_trajectory(
        model=model,
        initial_qpos=initial_qpos,
        source_center=source_center,
        command_center=command_center,
        pick_task=pick_task,
        placement_task=(placement_task),
        physics=physics,
        screen=screen,
    )

    expected_frames = (
        trajectory.source_frame_count
        + trajectory.transport_frames
        + trajectory.descent_frames
        + trajectory.release_frames
        + trajectory.retract_frames
        + trajectory.settle_frames
    )

    if trajectory.frame_count != expected_frames:
        raise RuntimeError("Unexpected trajectory length.")

    print(
        "trajectory frames:",
        trajectory.frame_count,
    )

    print(
        "trajectory seconds:",
        (trajectory.frame_count / trajectory.rate_hz),
    )

    print(
        "source center:",
        source_center,
    )

    print(
        "formal target:",
        target_center,
    )

    print(
        "scripted command reference:",
        command_center,
    )

    print(
        "render offsamples:",
        render_offsamples,
    )

    height = int(dataset_config["images"]["height"])

    width = int(dataset_config["images"]["width"])

    renderer = mujoco.Renderer(
        model,
        height=height,
        width=width,
    )

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=int(dataset_config["fps"]),
        features=features,
        root=args.output_root,
        robot_type=dataset_config["robot_type"],
        use_videos=bool(dataset_config["images"]["use_videos"]),
    )

    joint_names = list(dataset_config["state"]["mujoco_joints"])

    task_adapter = build_task_adapter(
        task=placement_task,
        resources={
            "object_site_id": object_site_id,
            "object_body_id": object_body_id,
            "object_geom_ids": object_geom_ids,
            "gripper_geom_ids": gripper_geom_ids,
        },
    )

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
        actuator,
        value,
    ) in zip(
        arm_actuators,
        trajectory.arm_qpos[0],
        strict=True,
    ):
        data.ctrl[actuator] = float(value)

    data.ctrl[gripper_actuator] = OPEN_CTRL

    mujoco.mj_forward(
        model,
        data,
    )

    task_adapter.reset(data=data)

    physics_rate_hz = 1.0 / float(model.opt.timestep)

    physics_step_count = 0

    try:
        for frame_index in range(trajectory.frame_count):
            frame: dict[
                str,
                object,
            ] = {}

            state = get_state(
                model,
                data,
                joint_names,
            )

            if state.shape != (6,):
                raise RuntimeError(f"state shape={state.shape}")

            frame["observation.state"] = state

            for camera in dataset_config["cameras"].values():
                camera_name = camera["mujoco_name"]

                lerobot_key = camera["lerobot_key"]

                renderer.update_scene(
                    data,
                    camera=camera_name,
                )

                image = renderer.render().copy()

                if image.shape != (
                    height,
                    width,
                    3,
                ):
                    raise RuntimeError(f"{camera_name}: unexpected image shape {image.shape}")

                frame[lerobot_key] = image

            arm_target = np.asarray(
                trajectory.arm_qpos[frame_index],
                dtype=np.float32,
            )

            close_fraction = float(trajectory.gripper_close_fraction[frame_index])

            gripper_target = OPEN_CTRL + close_fraction * (CLOSED_CTRL - OPEN_CTRL)

            action = np.concatenate(
                [
                    arm_target,
                    np.asarray(
                        [gripper_target],
                        dtype=np.float32,
                    ),
                ]
            ).astype(
                np.float32,
                copy=False,
            )

            if action.shape != (6,):
                raise RuntimeError(f"action shape={action.shape}")

            frame["action"] = action

            frame["task"] = placement_task["instruction"]

            dataset.add_frame(frame)

            for (
                actuator,
                value,
            ) in zip(
                arm_actuators,
                arm_target,
                strict=True,
            ):
                data.ctrl[actuator] = float(value)

            data.ctrl[gripper_actuator] = float(gripper_target)

            target_steps = round((frame_index + 1) * physics_rate_hz / trajectory.rate_hz)

            while physics_step_count < target_steps:
                mujoco.mj_step(
                    model,
                    data,
                )

                physics_step_count += 1

            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError(f"Simulation became non-finite at frame={frame_index}")

            task_adapter.update(
                data=data,
                frame_index=frame_index,
            )

        dataset_duration_s = trajectory.frame_count / trajectory.rate_hz

        expected_physics_steps = round(
            trajectory.frame_count * physics_rate_hz / trajectory.rate_hz
        )

        expected_physics_time_s = expected_physics_steps / physics_rate_hz

        if physics_step_count != expected_physics_steps:
            raise RuntimeError(
                "Unexpected physics step count: "
                f"{physics_step_count}, "
                f"expected {expected_physics_steps}"
            )

        if not math.isclose(
            data.time,
            expected_physics_time_s,
            abs_tol=1e-8,
        ):
            raise RuntimeError(
                "Unexpected final physics time: "
                f"{data.time:.9f}, "
                f"expected {expected_physics_time_s:.9f}"
            )

        outcome = task_adapter.finalize()

        print()
        print("=== formal task outcome ===")

        print(
            "success:",
            int(outcome.success),
        )

        print(
            "success_frame:",
            outcome.success_frame,
        )

        for (
            key,
            value,
        ) in outcome.metrics.items():
            print(
                f"{key}:",
                value,
            )

        if not outcome.success:
            raise RuntimeError(
                "Smoke trajectory failed the frozen precision-place success criterion."
            )

        dataset.save_episode(parallel_encoding=False)

        manifest = {
            "status": "smoke_dataset_validated",
            "episode_count": 1,
            "frame_count": trajectory.frame_count,
            "fps": trajectory.rate_hz,
            "dataset_duration_s": dataset_duration_s,
            "physics_duration_s": expected_physics_time_s,
            "physics_steps": expected_physics_steps,
            "physics_timestep_s": float(model.opt.timestep),
            "render_offsamples": render_offsamples,
            "instruction": placement_task["instruction"],
            "source_center_m": source_center.tolist(),
            "formal_target_center_m": target_center.tolist(),
            "scripted_command_center_m": command_center.tolist(),
            "scripted_command_offset_m": [
                COMMAND_OFFSET_X_M,
                COMMAND_OFFSET_Y_M,
                0.0,
            ],
            "formal_success": bool(outcome.success),
            "success_frame": outcome.success_frame,
            "task_metrics": dict(outcome.metrics),
        }

        manifest_path = args.output_root / "smoke_manifest.json"

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        print()
        print(
            "saved dataset:",
            args.output_root,
        )

        print(
            "saved manifest:",
            manifest_path,
        )

    finally:
        renderer.close()


if __name__ == "__main__":
    main()
