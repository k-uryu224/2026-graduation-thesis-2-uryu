#!/usr/bin/env python3
"""Generate the frozen precision-placement training dataset."""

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

DEFAULT_OUTPUT_ROOT = ROOT / ("results/lerobot_datasets/so101_precision_place_train_v1_60eps")

DEFAULT_REPO_ID = "local/so101_precision_place_train_v1_60eps"

DEFAULT_PROTOCOL_PATH = ROOT / "configs/dataset/precision_place_train_v1.yaml"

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
        "--protocol-config",
        type=Path,
        default=DEFAULT_PROTOCOL_PATH,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--max-episodes",
        type=int,
        default=None,
        help=("Development-only cap. Omit for the frozen 60-episode dataset."),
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

    protocol_path = args.protocol_config

    if not protocol_path.is_absolute():
        protocol_path = ROOT / protocol_path

    variation_path = ROOT / "configs/trajectory/precision_place_variations_v1.json"

    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            raise SystemExit("--max-episodes must be positive.")

    if args.output_root.exists():
        if not args.overwrite:
            raise SystemExit(
                "Output already exists:\n"
                f"{args.output_root}\n\n"
                "Use --overwrite only when intentionally "
                "regenerating the dataset."
            )

        shutil.rmtree(args.output_root)

    protocol = yaml.safe_load(protocol_path.read_text(encoding="utf-8"))

    variations_payload = json.loads(variation_path.read_text(encoding="utf-8"))

    if protocol["id"] not in {
        "precision_place_train_v1",
        "precision_place_train_v2_no_msaa",
    }:
        raise RuntimeError("Unexpected training protocol.")

    if not bool(protocol["frozen"]):
        raise RuntimeError("Training protocol must be frozen.")

    variations = variations_payload["variations"]

    expected_ids = [f"v{i:02d}" for i in range(20)]

    actual_ids = [variation["id"] for variation in variations]

    if actual_ids != expected_ids:
        raise RuntimeError("Variation fixture differs from frozen v00-v19 ordering.")

    train_positions = [
        np.asarray(
            position,
            dtype=float,
        )
        for position in protocol["train"]["source_positions_m"]
    ]

    episode_specs = [
        (
            source_center,
            variation,
        )
        for source_center in train_positions
        for variation in variations
    ]

    frozen_total = int(protocol["train"]["total_episodes"])

    if len(episode_specs) != frozen_total or frozen_total != 60:
        raise RuntimeError("Frozen training protocol must contain exactly 60 episodes.")

    if args.max_episodes is not None and args.max_episodes > frozen_total:
        raise SystemExit("--max-episodes cannot exceed 60.")

    execution_specs = episode_specs

    if args.max_episodes is not None:
        execution_specs = episode_specs[: args.max_episodes]

    physics = load_script_module(
        "precision_place_train_physics",
        PHYSICS_CHECK_PATH,
    )

    screen = load_script_module(
        "precision_place_train_screen",
        SCREEN_PATH,
    )

    pick_task = load_yaml_task(ROOT / "configs/task/pick_object.yaml")

    placement_task = load_yaml_task(ROOT / protocol["task_config"]["path"])

    dataset_config = load_lerobot_dataset_config(ROOT / protocol["dataset_config"]["path"])

    features = build_lerobot_features(dataset_config)

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))

    if "render" in protocol and "offsamples" in protocol["render"]:
        model.vis.quality.offsamples = int(protocol["render"]["offsamples"])

    render_offsamples = int(model.vis.quality.offsamples)

    print(
        "render offsamples:",
        render_offsamples,
    )

    data = mujoco.MjData(model)

    target_center = np.asarray(
        placement_task["target"]["center_m"],
        dtype=float,
    )

    command_offset = np.asarray(
        protocol["scripted_controller_calibration"]["command_offset_m"],
        dtype=float,
    )

    if command_offset.shape != (3,):
        raise RuntimeError("command_offset_m must have shape (3,).")

    command_center = target_center + command_offset

    expected_frame_count = int(protocol["episode"]["expected_frame_count"])

    expected_fps = float(protocol["episode"]["fps"])

    object_site_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_SITE,
        "target_box_center",
    )

    object_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        physics.TARGET_BOX_BODY_NAME,
    )

    gripper_body_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_BODY,
        physics.GRIPPER_LINK_BODY_NAME,
    )

    if (
        min(
            object_site_id,
            object_body_id,
            gripper_body_id,
        )
        < 0
    ):
        raise RuntimeError("Required MuJoCo resource not found.")

    object_body_ids = physics.descendant_body_ids(
        model,
        object_body_id,
    )

    gripper_body_ids = physics.descendant_body_ids(
        model,
        gripper_body_id,
    )

    object_geom_ids = physics.object_geom_ids(
        model,
        object_body_ids,
    )

    gripper_geom_ids = physics.object_geom_ids(
        model,
        gripper_body_ids,
    )

    arm_actuators = [
        actuator_id(
            model,
            joint_name,
        )
        for joint_name in physics.ARM_JOINT_NAMES
    ]

    gripper_actuator = actuator_id(
        model,
        physics.GRIPPER_JOINT_NAME,
    )

    joint_names = list(dataset_config["state"]["mujoco_joints"])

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

    task_adapter = build_task_adapter(
        task=placement_task,
        resources={
            "object_site_id": object_site_id,
            "object_body_id": object_body_id,
            "object_geom_ids": object_geom_ids,
            "gripper_geom_ids": gripper_geom_ids,
        },
    )

    physics_rate_hz = 1.0 / float(model.opt.timestep)

    manifest_rows: list[dict] = []

    manifest_path = args.output_root / "train_manifest.json"

    def write_manifest(
        *,
        status: str,
        failed_episode: dict | None = None,
    ) -> None:
        manifest = {
            "status": status,
            "protocol_id": protocol["id"],
            "frozen_protocol": bool(protocol["frozen"]),
            "render_offsamples": render_offsamples,
            "planned_episode_count": frozen_total,
            "execution_episode_count": len(execution_specs),
            "completed_episode_count": len(manifest_rows),
            "development_max_episodes": args.max_episodes,
            "instruction": placement_task["instruction"],
            "formal_target_center_m": target_center.tolist(),
            "scripted_command_center_m": command_center.tolist(),
            "scripted_command_offset_m": command_offset.tolist(),
            "episodes": manifest_rows,
        }

        if failed_episode is not None:
            manifest["failed_episode"] = failed_episode

        manifest_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    write_manifest(status="starting")

    try:
        for (
            episode_index,
            (
                source_center,
                variation,
            ),
        ) in enumerate(execution_specs):
            variation_id = str(variation["id"])

            print()
            print("=" * 72)
            print(
                "episode "
                f"{episode_index + 1:02d}"
                f"/{len(execution_specs):02d}"
                "  source="
                f"{source_center.tolist()}"
                f"  {variation_id}"
            )

            try:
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

                offsets_deg = np.asarray(
                    variation["home_joint_offsets_deg"],
                    dtype=float,
                )

                if offsets_deg.shape != (5,):
                    raise RuntimeError(
                        f"{variation_id}: home_joint_offsets_deg must have shape (5,)."
                    )

                offsets_rad = np.deg2rad(offsets_deg)

                for (
                    joint_name,
                    offset_rad,
                ) in zip(
                    physics.ARM_JOINT_NAMES,
                    offsets_rad,
                    strict=True,
                ):
                    initial_qpos[
                        qpos_address(
                            model,
                            joint_name,
                        )
                    ] += float(offset_rad)

                initial_qpos[
                    qpos_address(
                        model,
                        physics.GRIPPER_JOINT_NAME,
                    )
                ] = OPEN_CTRL

                pre_grasp_z_offset_m = float(variation["pregrasp_z_offset_m"])

                trajectory = build_precision_place_trajectory(
                    model=model,
                    initial_qpos=initial_qpos,
                    source_center=source_center,
                    command_center=command_center,
                    pick_task=pick_task,
                    placement_task=placement_task,
                    physics=physics,
                    screen=screen,
                    pre_grasp_z_offset_m=(pre_grasp_z_offset_m),
                )

                if trajectory.frame_count != expected_frame_count:
                    raise RuntimeError(
                        f"{variation_id}: "
                        "unexpected frame count "
                        f"{trajectory.frame_count}; "
                        "expected "
                        f"{expected_frame_count}"
                    )

                if not math.isclose(
                    trajectory.rate_hz,
                    expected_fps,
                ):
                    raise RuntimeError(
                        f"{variation_id}: "
                        "unexpected fps "
                        f"{trajectory.rate_hz}; "
                        f"expected {expected_fps}"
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

                physics_step_count = 0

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
                            raise RuntimeError(
                                f"{camera_name}: unexpected image shape {image.shape}"
                            )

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

                expected_physics_steps = round(
                    trajectory.frame_count * physics_rate_hz / trajectory.rate_hz
                )

                expected_physics_time_s = expected_physics_steps / physics_rate_hz

                if physics_step_count != expected_physics_steps:
                    raise RuntimeError(
                        "Unexpected physics "
                        "step count: "
                        f"{physics_step_count}; "
                        "expected "
                        f"{expected_physics_steps}"
                    )

                if not math.isclose(
                    float(data.time),
                    expected_physics_time_s,
                    abs_tol=1e-8,
                ):
                    raise RuntimeError(
                        "Unexpected final "
                        "physics time: "
                        f"{data.time:.9f}; "
                        "expected "
                        f"{expected_physics_time_s:.9f}"
                    )

                outcome = task_adapter.finalize()

                print(
                    "formal success:",
                    int(outcome.success),
                )

                print(
                    "final_xy_error_mm:",
                    outcome.metrics["final_xy_error_mm"],
                )

                print(
                    "stable_duration_s:",
                    outcome.metrics["stable_duration_s"],
                )

                if not outcome.success:
                    raise RuntimeError(
                        "Frozen condition failed formal precision-place success criterion."
                    )

                dataset.save_episode(parallel_encoding=False)

                manifest_rows.append(
                    {
                        "episode_index": episode_index,
                        "source_center_m": source_center.tolist(),
                        "variation_id": variation_id,
                        "home_joint_offsets_deg": [float(value) for value in offsets_deg],
                        "pregrasp_z_offset_m": pre_grasp_z_offset_m,
                        "frame_count": trajectory.frame_count,
                        "fps": trajectory.rate_hz,
                        "physics_steps": expected_physics_steps,
                        "physics_duration_s": expected_physics_time_s,
                        "success": bool(outcome.success),
                        "success_frame": outcome.success_frame,
                        "task_metrics": dict(outcome.metrics),
                    }
                )

                write_manifest(status="in_progress")

                print(
                    "PASS",
                    f"{variation_id}",
                    "source=",
                    source_center.tolist(),
                )

            except Exception as exc:
                write_manifest(
                    status=("failed_fixed_condition"),
                    failed_episode={
                        "episode_index": episode_index,
                        "source_center_m": source_center.tolist(),
                        "variation_id": variation_id,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )

                raise RuntimeError(
                    "Fixed training condition "
                    "failed: "
                    f"episode={episode_index}, "
                    f"source={source_center.tolist()}, "
                    f"variation={variation_id}"
                ) from exc

        final_status = (
            "validated_complete" if args.max_episodes is None else "development_subset_complete"
        )

        write_manifest(status=final_status)

        print()
        print(
            "saved dataset:",
            args.output_root,
        )

        print(
            "saved manifest:",
            manifest_path,
        )

        print(
            "completed episodes:",
            len(manifest_rows),
        )

        print(
            "status:",
            final_status,
        )

    finally:
        renderer.close()


if __name__ == "__main__":
    main()
