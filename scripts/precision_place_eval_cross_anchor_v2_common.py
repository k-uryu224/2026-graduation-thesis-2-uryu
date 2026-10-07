#!/usr/bin/env python3
"""Shared precision-placement v1 closed-loop evaluation helpers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import mujoco
import numpy as np
import yaml

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from so101_vla_response.benchmark.tasks.factory import build_task_adapter  # noqa: E402

PROTOCOL_PATH = ROOT / "configs/evaluation/precision_place_v1.yaml"
GENERATOR_PATH = ROOT / "scripts/generate_lerobot_precision_place_train_dataset.py"
PHYSICS_PATH = ROOT / "scripts/check_grasp_physics.py"

ROBOT_TYPE = "so101_mujoco"
ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]
PRECISION_METRIC_NAMES = [
    "benchmark_version",
    "contained",
    "released",
    "stable",
    "stable_duration_s",
    "final_x_error_mm",
    "final_y_error_mm",
    "final_xy_error_mm",
    "final_yaw_error_deg",
    "post_release_xy_excursion_mm",
]


@dataclass(frozen=True)
class EvalConfig:
    protocol: dict[str, Any]
    task: dict[str, Any]
    dataset_config: dict[str, Any]
    variations: list[dict[str, Any]]
    object_xs: list[float]
    noise_seeds: list[int]
    frames: int
    fps: float
    checkpoint: Path
    output_dir: Path
    overwrite: bool
    resume: bool


@dataclass
class RolloutResult:
    success: bool
    success_frame: int | None
    metrics: dict[str, Any]
    total_clipped_values: int
    max_clip_delta: float
    chunk_count: int
    initial_state: np.ndarray
    clip_count_by_action: np.ndarray
    max_clip_by_action: np.ndarray
    first_chunk_noise_sha256: str
    first_raw_action_chunk_sha256: str
    first_action_chunk_sha256: str
    first_observation_state_sha256: str
    first_observation_top_sha256: str
    first_observation_wrist_sha256: str
    first_preprocessed_batch_sha256: str


def load_script_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def configure_deterministic_inference() -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to configure deterministic inference.")

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_rollout_rngs(seed: int) -> None:
    if torch is None:
        raise RuntimeError("PyTorch is required to seed rollout RNGs.")

    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def numpy_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def tensor_sha256(tensor: Any) -> str:
    return hashlib.sha256(tensor_raw_bytes(tensor)).hexdigest()


def tensor_raw_bytes(tensor: Any) -> bytes:
    cpu_tensor = tensor.detach().cpu().contiguous()

    if cpu_tensor.numel() == 0:
        return b""

    byte_view = cpu_tensor.reshape(-1).view(torch.uint8)
    return byte_view.numpy().tobytes()


def update_hash_text(hasher: Any, value: str) -> None:
    encoded = value.encode("utf-8")
    hasher.update(len(encoded).to_bytes(8, byteorder="big"))
    hasher.update(encoded)


def update_hash_array(hasher: Any, *, path: str, array: np.ndarray) -> None:
    contiguous = np.ascontiguousarray(array)
    update_hash_text(hasher, path)
    update_hash_text(hasher, str(contiguous.dtype))
    update_hash_text(hasher, json.dumps(list(contiguous.shape), separators=(",", ":")))
    hasher.update(contiguous.tobytes())


def update_hash_tensor(hasher: Any, *, path: str, tensor: Any) -> None:
    cpu_tensor = tensor.detach().cpu().contiguous()
    update_hash_text(hasher, path)
    update_hash_text(hasher, str(cpu_tensor.dtype))
    update_hash_text(hasher, json.dumps(list(cpu_tensor.shape), separators=(",", ":")))
    hasher.update(tensor_raw_bytes(cpu_tensor))


def model_state_sha256(policy: Any) -> str:
    hasher = hashlib.sha256()

    entries = [("parameter", name, value) for name, value in policy.named_parameters()]
    entries.extend(("buffer", name, value) for name, value in policy.named_buffers())

    for kind, name, value in sorted(entries, key=lambda item: (item[1], item[0])):
        update_hash_text(hasher, kind)
        update_hash_text(hasher, name)
        update_hash_tensor(hasher, path=name, tensor=value)

    return hasher.hexdigest()


def update_hash_nested(hasher: Any, *, path: str, value: Any) -> None:
    update_hash_text(hasher, path)
    update_hash_text(hasher, type(value).__name__)

    if torch is not None and isinstance(value, torch.Tensor):
        update_hash_tensor(hasher, path=path, tensor=value)
        return

    if isinstance(value, np.ndarray):
        update_hash_array(hasher, path=path, array=value)
        return

    if isinstance(value, dict):
        for key in sorted(value.keys(), key=str):
            key_text = str(key)
            update_hash_text(hasher, key_text)
            update_hash_nested(
                hasher,
                path=f"{path}.{key_text}" if path else key_text,
                value=value[key],
            )
        return

    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            update_hash_nested(
                hasher,
                path=f"{path}[{index}]",
                value=item,
            )
        return

    if isinstance(value, (str, int, float, bool)) or value is None:
        update_hash_text(
            hasher,
            json.dumps(value, sort_keys=True, separators=(",", ":")),
        )
        return

    raise TypeError(f"Unsupported batch fingerprint value at {path}: {type(value)!r}")


def nested_sha256(value: Any) -> str:
    hasher = hashlib.sha256()
    update_hash_nested(hasher, path="", value=value)
    return hasher.hexdigest()


def observation_image_sha256(
    *,
    observation: dict[str, Any],
    dataset_config: dict[str, Any],
    camera_key: str,
) -> str:
    lerobot_key = dataset_config["cameras"][camera_key]["lerobot_key"]
    return numpy_sha256(observation[lerobot_key])


def load_protocol(path: Path | None = None) -> dict[str, Any]:
    protocol_path = PROTOCOL_PATH if path is None else Path(path)
    protocol = load_yaml(protocol_path)

    allowed_ids = {
        "precision_place_eval_v1",
        "precision_place_eval_v2_no_msaa",
        "precision_place_kd_v1_confirmatory",
        "precision_place_response_kd_v1_confirmatory",
        "precision_place_cross_anchor_response_kd_v2_development",
        "precision_place_cross_anchor_response_kd_v2_final",
    }
    if protocol["id"] not in allowed_ids:
        raise RuntimeError("Unexpected precision placement evaluation protocol.")

    if not bool(protocol["frozen"]):
        raise RuntimeError("Precision placement evaluation protocol must be frozen.")

    if protocol["formal_evaluation"]["success_definition"] != "contained_released_stable":
        raise RuntimeError("Unexpected precision placement success definition.")

    if bool(protocol["controller_calibration"]["apply_scripted_command_offset_to_policy"]):
        raise RuntimeError("Scripted calibration must not be applied to policy actions.")

    render = protocol.get("render", {})
    if "offsamples" in render:
        offsamples = int(render["offsamples"])
        if offsamples < 0:
            raise RuntimeError("render.offsamples must be non-negative.")

    if protocol["id"] in {
        "precision_place_eval_v2_no_msaa",
        "precision_place_kd_v1_confirmatory",
        "precision_place_response_kd_v1_confirmatory",
        "precision_place_cross_anchor_response_kd_v2_development",
        "precision_place_cross_anchor_response_kd_v2_final",
    }:
        if int(render.get("offsamples", -1)) != 0:
            raise RuntimeError(
                "No-MSAA precision-place protocols require render.offsamples: 0."
            )

    protocol["_protocol_path"] = str(protocol_path.resolve())
    return protocol


def apply_render_config(model: mujoco.MjModel, protocol: dict[str, Any]) -> int:
    requested_offsamples = protocol.get("render", {}).get("offsamples")
    if requested_offsamples is not None:
        model.vis.quality.offsamples = int(requested_offsamples)
    return int(model.vis.quality.offsamples)


def parse_float_list(values: list[float] | None, default_values: list[Any]) -> list[float]:
    source = values if values is not None else default_values
    return [float(value) for value in source]


def parse_int_list(values: list[int] | None, default_values: list[Any]) -> list[int]:
    source = values if values is not None else default_values
    return [int(value) for value in source]


def add_common_cli(
    parser: argparse.ArgumentParser,
    *,
    default_checkpoint: Path,
    default_protocol: Path = PROTOCOL_PATH,
) -> None:
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--protocol", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--object-xs", type=float, nargs="+", default=None)
    parser.add_argument("--variation-ids", nargs="+", default=None)
    parser.add_argument("--noise-seeds", type=int, nargs="+", default=None)
    parser.add_argument("--frames", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.set_defaults(
        default_checkpoint=default_checkpoint,
        default_protocol=default_protocol,
    )


def load_eval_config(args: argparse.Namespace) -> EvalConfig:
    requested_protocol = getattr(args, "protocol", None)
    default_protocol = getattr(args, "default_protocol", PROTOCOL_PATH)
    protocol_path = Path(
        requested_protocol if requested_protocol is not None else default_protocol
    )
    if not protocol_path.is_absolute():
        protocol_path = ROOT / protocol_path

    protocol = load_protocol(protocol_path)
    task = load_yaml(ROOT / protocol["task"]["path"])["task"]
    dataset_config = load_yaml(ROOT / protocol["dataset"]["path"])

    if task["instruction"] != dataset_config["task"]:
        raise RuntimeError("Task instruction and dataset task text differ.")

    variations_payload = json.loads(
        (ROOT / protocol["variations"]["fixture"]).read_text(encoding="utf-8")
    )
    all_variations = list(variations_payload["variations"])
    expected_ids = [str(value) for value in protocol["variations"]["ids"]]
    actual_ids = [str(variation["id"]) for variation in all_variations]
    if actual_ids != expected_ids:
        raise RuntimeError("Variation fixture IDs differ from the selected frozen protocol.")

    if args.variation_ids is None:
        variations = all_variations
    else:
        requested = set(args.variation_ids)
        variations = [variation for variation in all_variations if variation["id"] in requested]
        missing = requested - {variation["id"] for variation in variations}
        if missing:
            raise RuntimeError(f"Unknown variation IDs: {sorted(missing)}")

    object_xs = parse_float_list(args.object_xs, protocol["positions"]["ordered_x_m"])
    noise_seeds = parse_int_list(args.noise_seeds, protocol["policy_noise_seeds"])
    frames = int(args.frames if args.frames is not None else protocol["rollout"]["frames"])
    fps = float(protocol["rollout"]["fps"])

    checkpoint = Path(args.checkpoint if args.checkpoint is not None else args.default_checkpoint)
    if not checkpoint.is_absolute():
        checkpoint = ROOT / checkpoint

    return EvalConfig(
        protocol=protocol,
        task=task,
        dataset_config=dataset_config,
        variations=variations,
        object_xs=object_xs,
        noise_seeds=noise_seeds,
        frames=frames,
        fps=fps,
        checkpoint=checkpoint.resolve(),
        output_dir=args.output_dir.resolve(),
        overwrite=bool(args.overwrite),
        resume=bool(args.resume),
    )


def position_type(protocol: dict[str, Any], object_x: float) -> str:
    training_xs = [float(value) for value in protocol["positions"]["training_x_m"]]
    unseen_xs = [float(value) for value in protocol["positions"]["unseen_interpolation_x_m"]]

    if any(math.isclose(object_x, value, abs_tol=1e-9) for value in training_xs):
        return "training"
    if any(math.isclose(object_x, value, abs_tol=1e-9) for value in unseen_xs):
        return "unseen_interpolation"
    raise RuntimeError(f"Object x is outside the frozen protocol: {object_x}")


def source_center(object_x: float) -> np.ndarray:
    return np.asarray([float(object_x), 0.0, 0.065], dtype=float)


def setup_initial_state(
    *,
    gen: Any,
    physics: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    task: dict[str, Any],
    variation: dict[str, Any],
    object_x: float,
) -> np.ndarray:
    mujoco.mj_resetData(model, data)

    initial_qpos = data.qpos.copy()
    physics.set_object_position(model, initial_qpos, source_center(object_x))

    offsets_deg = np.asarray(variation["home_joint_offsets_deg"], dtype=float)
    if offsets_deg.shape != (5,):
        raise RuntimeError(f"{variation['id']}: home_joint_offsets_deg must have shape (5,).")

    for joint_name, offset_rad in zip(
        physics.ARM_JOINT_NAMES,
        np.deg2rad(offsets_deg),
        strict=True,
    ):
        initial_qpos[gen.qpos_address(model, joint_name)] += float(offset_rad)

    initial_qpos[gen.qpos_address(model, physics.GRIPPER_JOINT_NAME)] = gen.OPEN_CTRL

    data.qpos[:] = initial_qpos
    data.qvel[:] = 0.0
    if model.na > 0:
        data.act[:] = 0.0
    data.ctrl[:] = 0.0

    arm_actuators = [gen.actuator_id(model, name) for name in physics.ARM_JOINT_NAMES]
    gripper_actuator = gen.actuator_id(model, physics.GRIPPER_JOINT_NAME)

    for actuator, joint_name in zip(arm_actuators, physics.ARM_JOINT_NAMES, strict=True):
        data.ctrl[actuator] = float(initial_qpos[gen.qpos_address(model, joint_name)])
    data.ctrl[gripper_actuator] = gen.OPEN_CTRL

    mujoco.mj_forward(model, data)
    del task
    return initial_qpos


def render_observation(
    *,
    gen: Any,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    dataset_config: dict[str, Any],
) -> dict[str, Any]:
    joint_names = list(dataset_config["state"]["mujoco_joints"])
    state = gen.get_state(model, data, joint_names).copy().astype(np.float32)
    if state.shape != (6,):
        raise RuntimeError(f"Expected 6DoF observation.state, got {state.shape}")

    observation: dict[str, Any] = {"observation.state": state}

    for camera in dataset_config["cameras"].values():
        renderer.update_scene(data, camera=camera["mujoco_name"])
        observation[camera["lerobot_key"]] = renderer.render().copy()

    return observation


def process_observation(
    *,
    observation: dict[str, Any],
    preprocessor: Any,
    device: torch.device,
    instruction: str,
) -> Any:
    try:
        from lerobot.utils.control_utils import prepare_observation_for_inference
    except ImportError:
        from lerobot.common.control_utils import prepare_observation_for_inference

    batch = prepare_observation_for_inference(
        observation.copy(),
        device,
        instruction,
        ROBOT_TYPE,
    )
    return preprocessor(batch)


def precision_resources(model: mujoco.MjModel, physics: Any) -> dict[str, Any]:
    object_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "target_box_center")
    object_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, physics.TARGET_BOX_BODY_NAME
    )
    gripper_body_id = mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_BODY, physics.GRIPPER_LINK_BODY_NAME
    )
    jaw_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, physics.JAW_LINK_BODY_NAME)

    if min(object_site_id, object_body_id, gripper_body_id, jaw_body_id) < 0:
        raise RuntimeError("Required precision-place MuJoCo resource not found.")

    object_body_ids = physics.descendant_body_ids(model, object_body_id)
    gripper_body_ids = physics.descendant_body_ids(model, gripper_body_id)
    jaw_body_ids = physics.descendant_body_ids(model, jaw_body_id)
    fixed_gripper_body_ids = gripper_body_ids - jaw_body_ids

    moving_geoms = physics.object_geom_ids(model, jaw_body_ids)
    fixed_geoms = physics.object_geom_ids(model, fixed_gripper_body_ids)

    return {
        "object_site_id": int(object_site_id),
        "object_body_id": int(object_body_id),
        "object_geom_ids": physics.object_geom_ids(model, object_body_ids),
        "gripper_geom_ids": set(moving_geoms) | set(fixed_geoms),
    }


def actuator_ids_and_ranges(
    *,
    gen: Any,
    physics: Any,
    model: mujoco.MjModel,
) -> tuple[np.ndarray, np.ndarray]:
    arm_actuators = [gen.actuator_id(model, name) for name in physics.ARM_JOINT_NAMES]
    gripper_actuator = gen.actuator_id(model, physics.GRIPPER_JOINT_NAME)
    actuator_ids = np.asarray(arm_actuators + [gripper_actuator], dtype=int)
    ctrl_ranges = np.asarray(
        [model.actuator_ctrlrange[actuator] for actuator in actuator_ids],
        dtype=np.float32,
    )
    return actuator_ids, ctrl_ranges


def run_rollout(
    *,
    gen: Any,
    physics: Any,
    policy: Any,
    preprocessor: Any,
    postprocessor: Any,
    predict_chunk: Callable[[Any, Any, torch.Generator], tuple[Any, Any]],
    device: torch.device,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    renderer: mujoco.Renderer,
    dataset_config: dict[str, Any],
    task: dict[str, Any],
    variation: dict[str, Any],
    object_x: float,
    noise_seed: int,
    frames: int,
    fps: float,
    actuator_ids: np.ndarray,
    ctrl_ranges: np.ndarray,
    resources: dict[str, Any],
) -> RolloutResult:
    seed_rollout_rngs(int(noise_seed))

    physics_rate_hz = 1.0 / float(model.opt.timestep)

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    setup_initial_state(
        gen=gen,
        physics=physics,
        model=model,
        data=data,
        task=task,
        variation=variation,
        object_x=object_x,
    )

    observation = render_observation(
        gen=gen,
        model=model,
        data=data,
        renderer=renderer,
        dataset_config=dataset_config,
    )
    initial_state = observation["observation.state"].copy().astype(np.float32)

    task_adapter = build_task_adapter(task=task, resources=resources)
    task_adapter.reset(data=data)

    noise_generator = torch.Generator(device=device)
    noise_generator.manual_seed(int(noise_seed))

    execution_horizon = min(policy.config.n_action_steps, policy.config.chunk_size)
    active_chunk: np.ndarray | None = None
    chunk_cursor = 0
    chunk_index = -1
    physics_step_count = 0

    total_clipped_values = 0
    max_clip_delta = 0.0
    clip_count_by_action = np.zeros(6, dtype=np.int64)
    max_clip_by_action = np.zeros(6, dtype=np.float64)
    first_chunk_noise_sha256 = ""
    first_raw_action_chunk_sha256 = ""
    first_action_chunk_sha256 = ""
    first_observation_state_sha256 = ""
    first_observation_top_sha256 = ""
    first_observation_wrist_sha256 = ""
    first_preprocessed_batch_sha256 = ""

    for frame_index in range(frames):
        if active_chunk is None or chunk_cursor >= execution_horizon:
            if frame_index != 0:
                observation = render_observation(
                    gen=gen,
                    model=model,
                    data=data,
                    renderer=renderer,
                    dataset_config=dataset_config,
                )

            if chunk_index == -1:
                first_observation_state_sha256 = numpy_sha256(observation["observation.state"])
                first_observation_top_sha256 = observation_image_sha256(
                    observation=observation,
                    dataset_config=dataset_config,
                    camera_key="top",
                )
                first_observation_wrist_sha256 = observation_image_sha256(
                    observation=observation,
                    dataset_config=dataset_config,
                    camera_key="wrist",
                )

            batch = process_observation(
                observation=observation,
                preprocessor=preprocessor,
                device=device,
                instruction=task["instruction"],
            )

            if chunk_index == -1:
                first_preprocessed_batch_sha256 = nested_sha256(batch)

            with torch.inference_mode():
                raw_chunk, chunk_noise = predict_chunk(batch, policy, noise_generator)
                if chunk_index == -1:
                    first_chunk_noise_sha256 = tensor_sha256(chunk_noise)
                    first_raw_action_chunk_sha256 = tensor_sha256(raw_chunk)
                processed_chunk = postprocessor(raw_chunk.clone())

            active_chunk = processed_chunk[0].detach().cpu().numpy().astype(np.float32)
            if active_chunk.shape != (policy.config.chunk_size, 6):
                raise RuntimeError(f"Unexpected action chunk shape: {active_chunk.shape}")

            if chunk_index == -1:
                first_action_chunk_sha256 = numpy_sha256(active_chunk)

            chunk_cursor = 0
            chunk_index += 1

        raw_action = active_chunk[chunk_cursor].copy()
        chunk_cursor += 1

        if not np.isfinite(raw_action).all():
            raise RuntimeError(f"Non-finite policy action at frame={frame_index}")

        applied_action = np.clip(raw_action, ctrl_ranges[:, 0], ctrl_ranges[:, 1])
        clip_delta = np.abs(applied_action - raw_action)
        clipped_mask = clip_delta > 1e-8

        clip_count_by_action += clipped_mask.astype(np.int64)
        max_clip_by_action = np.maximum(max_clip_by_action, clip_delta)
        total_clipped_values += int(clipped_mask.sum())
        max_clip_delta = max(max_clip_delta, float(clip_delta.max()))

        for actuator, value in zip(actuator_ids, applied_action, strict=True):
            data.ctrl[actuator] = float(value)

        target_steps = round((frame_index + 1) * physics_rate_hz / fps)
        while physics_step_count < target_steps:
            mujoco.mj_step(model, data)
            physics_step_count += 1

        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f"Simulation became non-finite at frame={frame_index}")

        task_adapter.update(data=data, frame_index=frame_index)

    expected_steps = round(frames * physics_rate_hz / fps)
    expected_time = expected_steps / physics_rate_hz
    if physics_step_count != expected_steps:
        raise RuntimeError(f"Unexpected physics step count: {physics_step_count}")
    if not math.isclose(float(data.time), expected_time, abs_tol=1e-8):
        raise RuntimeError(
            f"Unexpected final physics time: {float(data.time):.9f}; expected {expected_time:.9f}"
        )

    task_outcome = task_adapter.finalize()
    return RolloutResult(
        success=bool(task_outcome.success),
        success_frame=task_outcome.success_frame,
        metrics=dict(task_outcome.metrics),
        total_clipped_values=int(total_clipped_values),
        max_clip_delta=float(max_clip_delta),
        chunk_count=int(chunk_index + 1),
        initial_state=initial_state,
        clip_count_by_action=clip_count_by_action,
        max_clip_by_action=max_clip_by_action,
        first_chunk_noise_sha256=first_chunk_noise_sha256,
        first_raw_action_chunk_sha256=first_raw_action_chunk_sha256,
        first_action_chunk_sha256=first_action_chunk_sha256,
        first_observation_state_sha256=first_observation_state_sha256,
        first_observation_top_sha256=first_observation_top_sha256,
        first_observation_wrist_sha256=first_observation_wrist_sha256,
        first_preprocessed_batch_sha256=first_preprocessed_batch_sha256,
    )


def trial_key(seed: Any, variation_id: Any, object_x: Any) -> tuple[int, str, float]:
    return (int(seed), str(variation_id), round(float(object_x), 6))


def load_existing_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def row_fieldnames() -> list[str]:
    fields = [
        "noise_seed",
        "variation_id",
        "object_x_m",
        "position_type",
        "success",
        "success_frame",
        *PRECISION_METRIC_NAMES,
        "total_clipped_values",
        "max_clip_delta",
        "chunk_count",
        "model_state_sha256",
        "first_observation_state_sha256",
        "first_observation_top_sha256",
        "first_observation_wrist_sha256",
        "first_preprocessed_batch_sha256",
        "first_chunk_noise_sha256",
        "first_raw_action_chunk_sha256",
        "first_action_chunk_sha256",
        "initial_state_0",
        "initial_state_1",
        "initial_state_2",
        "initial_state_3",
        "initial_state_4",
        "initial_state_5",
    ]
    for name in ACTION_NAMES:
        fields.append(f"clip_count_{name}")
        fields.append(f"max_clip_{name}")
    return fields


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_aggregates(
    *,
    rows: list[dict[str, Any]],
    output_dir: Path,
    protocol: dict[str, Any],
    object_xs: list[float],
    seeds: list[int],
) -> list[dict[str, Any]]:
    parsed = [
        {
            "noise_seed": int(row["noise_seed"]),
            "variation_id": row["variation_id"],
            "object_x_m": float(row["object_x_m"]),
            "position_type": row["position_type"],
            "success": int(row["success"]),
            "stable_duration_s": float(row["stable_duration_s"]),
            "final_xy_error_mm": float(row["final_xy_error_mm"]),
            "post_release_xy_excursion_mm": float(row["post_release_xy_excursion_mm"]),
            "total_clipped_values": int(row["total_clipped_values"]),
            "max_clip_delta": float(row["max_clip_delta"]),
        }
        for row in rows
    ]

    position_rows = []
    for object_x in object_xs:
        subset = [row for row in parsed if math.isclose(row["object_x_m"], object_x, abs_tol=1e-9)]
        if not subset:
            continue
        successes = sum(row["success"] for row in subset)
        position_rows.append(
            {
                "object_x_m": object_x,
                "position_type": position_type(protocol, object_x),
                "n": len(subset),
                "successes": successes,
                "success_rate": successes / len(subset),
                "stable_duration_s_mean": float(
                    np.mean([row["stable_duration_s"] for row in subset])
                ),
                "final_xy_error_mm_mean": float(
                    np.mean([row["final_xy_error_mm"] for row in subset])
                ),
                "post_release_xy_excursion_mm_mean": float(
                    np.mean([row["post_release_xy_excursion_mm"] for row in subset])
                ),
                "clip_values_mean": float(np.mean([row["total_clipped_values"] for row in subset])),
                "max_clip_delta": float(max(row["max_clip_delta"] for row in subset)),
            }
        )

    write_csv(output_dir / "position_summary.csv", position_rows)

    seed_position_rows = []
    for seed in seeds:
        for object_x in object_xs:
            subset = [
                row
                for row in parsed
                if row["noise_seed"] == seed
                and math.isclose(row["object_x_m"], object_x, abs_tol=1e-9)
            ]
            if not subset:
                continue
            successes = sum(row["success"] for row in subset)
            seed_position_rows.append(
                {
                    "noise_seed": seed,
                    "object_x_m": object_x,
                    "position_type": position_type(protocol, object_x),
                    "n": len(subset),
                    "successes": successes,
                    "success_rate": successes / len(subset),
                }
            )

    write_csv(output_dir / "seed_position_summary.csv", seed_position_rows)
    return position_rows


def run_evaluation(
    *,
    args: argparse.Namespace,
    model_name: str,
    load_policy: Callable[[EvalConfig, torch.device], tuple[Any, Any, Any, str]],
    predict_chunk: Callable[[Any, Any, torch.Generator], tuple[Any, Any]],
    preprocessor_overrides_note: dict[str, Any] | None = None,
) -> None:
    config = load_eval_config(args)
    trial_csv = config.output_dir / "trial_summary.csv"

    if config.output_dir.exists():
        if config.overwrite:
            shutil.rmtree(config.output_dir)
        elif not config.resume:
            raise SystemExit(f"Output exists:\n{config.output_dir}\nUse --resume or --overwrite.")

    config.output_dir.mkdir(parents=True, exist_ok=True)

    existing_rows = load_existing_rows(trial_csv) if config.resume else []
    completed = {
        trial_key(row["noise_seed"], row["variation_id"], row["object_x_m"])
        for row in existing_rows
    }

    if torch is None:
        raise RuntimeError("PyTorch is required to run precision-place evaluation.")

    configure_deterministic_inference()

    gen = load_script_module("precision_place_train_generator_eval", GENERATOR_PATH)
    physics = load_script_module("precision_place_physics_eval", PHYSICS_PATH)

    device = torch.device("cuda")

    print(f"=== {config.protocol['id']} condition ===")
    print("model:", model_name)
    print("checkpoint:", config.checkpoint)
    print("positions:", config.object_xs)
    print("variations:", len(config.variations))
    print("seeds:", config.noise_seeds)
    print("frames:", config.frames)
    print("fps:", config.fps)
    print("already completed:", len(completed))

    policy, preprocessor, postprocessor, loaded_model_state_sha256 = load_policy(config, device)

    model = mujoco.MjModel.from_xml_path(str(ROOT / config.protocol["scene"]["path"]))
    render_offsamples = apply_render_config(model, config.protocol)
    print("render offsamples:", render_offsamples)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(
        model,
        height=int(config.dataset_config["images"]["height"]),
        width=int(config.dataset_config["images"]["width"]),
    )

    actuator_ids, ctrl_ranges = actuator_ids_and_ranges(
        gen=gen,
        physics=physics,
        model=model,
    )
    resources = precision_resources(model, physics)
    fieldnames = row_fieldnames()
    new_rows: list[dict[str, Any]] = []
    initial_state_refs: dict[tuple[int, str], np.ndarray] = {}
    run_counter = 0

    try:
        with trial_csv.open(
            "a" if config.resume and trial_csv.exists() else "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not config.resume or trial_csv.stat().st_size == 0:
                writer.writeheader()

            for seed in config.noise_seeds:
                for variation in config.variations:
                    variation_id = str(variation["id"])
                    for object_x in config.object_xs:
                        key = trial_key(seed, variation_id, object_x)
                        if key in completed:
                            continue

                        run_counter += 1
                        result = run_rollout(
                            gen=gen,
                            physics=physics,
                            policy=policy,
                            preprocessor=preprocessor,
                            postprocessor=postprocessor,
                            predict_chunk=predict_chunk,
                            device=device,
                            model=model,
                            data=data,
                            renderer=renderer,
                            dataset_config=config.dataset_config,
                            task=config.task,
                            variation=variation,
                            object_x=object_x,
                            noise_seed=seed,
                            frames=config.frames,
                            fps=config.fps,
                            actuator_ids=actuator_ids,
                            ctrl_ranges=ctrl_ranges,
                            resources=resources,
                        )

                        ref_key = (int(seed), variation_id)
                        if ref_key not in initial_state_refs:
                            initial_state_refs[ref_key] = result.initial_state.copy()
                        else:
                            diff = float(
                                np.max(np.abs(result.initial_state - initial_state_refs[ref_key]))
                            )
                            if diff > 1e-6:
                                raise RuntimeError(
                                    "Initial robot state changed across x for "
                                    f"seed={seed} {variation_id}: diff={diff}"
                                )

                        row: dict[str, Any] = {
                            "noise_seed": int(seed),
                            "variation_id": variation_id,
                            "object_x_m": float(object_x),
                            "position_type": position_type(config.protocol, object_x),
                            "success": int(result.success),
                            "success_frame": (
                                int(result.success_frame)
                                if result.success_frame is not None
                                else ""
                            ),
                            "total_clipped_values": result.total_clipped_values,
                            "max_clip_delta": result.max_clip_delta,
                            "chunk_count": result.chunk_count,
                            "model_state_sha256": loaded_model_state_sha256,
                            "first_observation_state_sha256": (
                                result.first_observation_state_sha256
                            ),
                            "first_observation_top_sha256": result.first_observation_top_sha256,
                            "first_observation_wrist_sha256": (
                                result.first_observation_wrist_sha256
                            ),
                            "first_preprocessed_batch_sha256": (
                                result.first_preprocessed_batch_sha256
                            ),
                            "first_chunk_noise_sha256": result.first_chunk_noise_sha256,
                            "first_raw_action_chunk_sha256": (result.first_raw_action_chunk_sha256),
                            "first_action_chunk_sha256": result.first_action_chunk_sha256,
                        }

                        for metric_name in PRECISION_METRIC_NAMES:
                            value = result.metrics[metric_name]
                            row[metric_name] = int(value) if isinstance(value, bool) else value

                        for i in range(6):
                            row[f"initial_state_{i}"] = float(result.initial_state[i])

                        for i, name in enumerate(ACTION_NAMES):
                            row[f"clip_count_{name}"] = int(result.clip_count_by_action[i])
                            row[f"max_clip_{name}"] = float(result.max_clip_by_action[i])

                        writer.writerow(row)
                        f.flush()
                        new_rows.append(row)
                        completed.add(key)

                        print(
                            f"[{run_counter:04d}] seed={seed} {variation_id} "
                            f"x={object_x:.3f} success={int(result.success)} "
                            f"stable={float(result.metrics['stable_duration_s']):.3f}s "
                            f"xy_err={float(result.metrics['final_xy_error_mm']):.2f}mm "
                            f"clips={result.total_clipped_values}"
                        )
    finally:
        renderer.close()

    all_rows: list[dict[str, Any]] = [*existing_rows, *new_rows]
    position_rows = write_aggregates(
        rows=all_rows,
        output_dir=config.output_dir,
        protocol=config.protocol,
        object_xs=config.object_xs,
        seeds=config.noise_seeds,
    )

    manifest = {
        "model": model_name,
        "protocol_path": str(
            Path(config.protocol["_protocol_path"]).resolve().relative_to(ROOT)
        ),
        "protocol_id": config.protocol["id"],
        "frozen_protocol": bool(config.protocol["frozen"]),
        "checkpoint": str(config.checkpoint),
        "model_state_sha256": loaded_model_state_sha256,
        "scene": config.protocol["scene"]["path"],
        "task": config.protocol["task"]["path"],
        "instruction": config.task["instruction"],
        "dataset": config.protocol["dataset"]["path"],
        "object_x_m": config.object_xs,
        "training_x_m": config.protocol["positions"]["training_x_m"],
        "unseen_interpolation_x_m": config.protocol["positions"]["unseen_interpolation_x_m"],
        "variation_ids": [variation["id"] for variation in config.variations],
        "noise_seeds": config.noise_seeds,
        "noise_pairing": (
            "The torch noise generator is reset with the rollout noise seed before "
            "each rollout, matching the existing batch evaluator fixed-noise pairing."
        ),
        "frames": config.frames,
        "fps": config.fps,
        "success_definition": config.protocol["formal_evaluation"]["success_definition"],
        "controller_calibration_applied_to_policy": False,
        "scripted_or_ik_actions_during_rollout": False,
        "action_execution": (
            f"{model_name} postprocessed learned policy action, clipped only to "
            "MuJoCo actuator ctrlrange."
        ),
        "preprocessor_overrides": preprocessor_overrides_note or {},
        "deterministic_inference": True,
        "global_rng_seeded_per_rollout": True,
        "torch_deterministic_algorithms": True,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "render_offsamples": render_offsamples,
        "completed_trials": len(all_rows),
    }

    (config.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print()
    print("=== position summary ===")
    for row in position_rows:
        print(
            f"x={row['object_x_m']:.3f} {row['position_type']:20s} "
            f"{row['successes']:3d}/{row['n']:3d} rate={row['success_rate']:.3f}"
        )

    print()
    print("completed trials:", len(all_rows))
    print("trial summary:", trial_csv)
    print("position summary:", config.output_dir / "position_summary.csv")
    print("seed-position summary:", config.output_dir / "seed_position_summary.csv")
    print("manifest:", config.output_dir / "manifest.json")


def build_processors(
    *,
    policy: Any,
    checkpoint: Path,
    device: torch.device,
    preprocessor_overrides: dict[str, Any] | None = None,
) -> tuple[Any, Any]:
    from lerobot.policies.factory import make_pre_post_processors

    overrides = {
        "device_processor": {
            "device": str(device),
        },
    }
    if preprocessor_overrides:
        overrides.update(preprocessor_overrides)

    return make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(checkpoint),
        preprocessor_overrides=overrides,
    )
