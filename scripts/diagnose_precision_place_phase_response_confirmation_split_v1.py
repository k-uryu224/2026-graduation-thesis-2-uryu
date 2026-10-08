#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import mujoco
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import precision_place_eval_direct_response_v3_common as common


DEFAULT_PROTOCOL = (
    ROOT
    / "configs/evaluation/"
      "precision_place_phase_response_confirmation_v1.yaml"
)

DEFAULT_OUTPUT = (
    ROOT
    / "results/"
      "precision_place_phase_response_confirmation_v1_split"
)

ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    return hashlib.sha256(
        array.tobytes()
    ).hexdigest()


def rms(values) -> float:
    array = np.asarray(
        values,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(array)
            )
        )
    )


def load_design(path: Path):
    path = path.resolve()

    design = yaml.safe_load(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        design["id"]
        != "precision_place_phase_response_confirmation_v1"
    ):
        raise RuntimeError(
            "Unexpected diagnostic protocol."
        )

    if not bool(design["frozen"]):
        raise RuntimeError(
            "Protocol must be frozen."
        )

    task = common.load_yaml(
        ROOT
        / design["task"]["path"]
    )["task"]

    dataset_config = common.load_yaml(
        ROOT
        / design["dataset"]["path"]
    )

    if (
        task["instruction"]
        != dataset_config["task"]
    ):
        raise RuntimeError(
            "Task text differs from dataset."
        )

    fixture_path = (
        ROOT
        / design[
            "source_rollout"
        ][
            "variations"
        ][
            "fixture"
        ]
    )

    fixture = json.loads(
        fixture_path.read_text(
            encoding="utf-8"
        )
    )

    variations = list(
        fixture["variations"]
    )

    expected_ids = [
        str(x)
        for x
        in design[
            "source_rollout"
        ][
            "variations"
        ][
            "ids"
        ]
    ]

    actual_ids = [
        str(v["id"])
        for v in variations
    ]

    if actual_ids != expected_ids:
        raise RuntimeError(
            "Fixture IDs differ from protocol."
        )

    if (
        int(
            fixture[
                "sampling"
            ][
                "seed"
            ]
        )
        != int(
            design[
                "source_rollout"
            ][
                "variations"
            ][
                "fixture_seed"
            ]
        )
    ):
        raise RuntimeError(
            "Fixture seed differs from protocol."
        )

    return (
        design,
        task,
        dataset_config,
        variations,
    )


def has_object_gripper_contact(
    data,
    resources,
):
    object_geoms = (
        resources["object_geom_ids"]
    )

    gripper_geoms = (
        resources["gripper_geom_ids"]
    )

    for index in range(
        int(data.ncon)
    ):
        contact = data.contact[index]

        g1 = int(contact.geom1)
        g2 = int(contact.geom2)

        if (
            (
                g1 in object_geoms
                and g2 in gripper_geoms
            )
            or
            (
                g2 in object_geoms
                and g1 in gripper_geoms
            )
        ):
            return True

    return False


def capture_state(data):
    return {
        "qpos":
            data.qpos.copy(),
        "qvel":
            data.qvel.copy(),
        "act":
            data.act.copy(),
        "ctrl":
            data.ctrl.copy(),
        "time":
            float(data.time),
    }


def restore_state(
    model,
    data,
    snapshot,
):
    data.qpos[:] = snapshot["qpos"]
    data.qvel[:] = snapshot["qvel"]

    if model.na > 0:
        data.act[:] = snapshot["act"]

    data.ctrl[:] = snapshot["ctrl"]
    data.time = float(
        snapshot["time"]
    )

    mujoco.mj_forward(
        model,
        data,
    )


def set_only_object_x(
    model,
    data,
    physics,
    object_x,
):
    joint_id = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_JOINT,
        physics.TARGET_BOX_FREEJOINT_NAME,
    )

    if joint_id < 0:
        raise RuntimeError(
            "Target object free joint not found."
        )

    address = int(
        model.jnt_qposadr[
            joint_id
        ]
    )

    qpos = data.qpos.copy()

    position = (
        qpos[
            address:
            address + 3
        ]
        .copy()
    )

    position[0] = float(
        object_x
    )

    physics.set_object_position(
        model,
        qpos,
        position,
    )

    data.qpos[:] = qpos

    mujoco.mj_forward(
        model,
        data,
    )


def phase_indices(
    first_contact_frame,
):
    T = int(
        first_contact_frame
    )

    if T <= 3:
        return None

    return {
        "t0":
            0,
        "t1":
            (T - 1) // 3,
        "t2":
            (
                2
                * (T - 1)
            ) // 3,
        "t3":
            T - 1,
    }


def collect_precontact_snapshots(
    *,
    gen,
    physics,
    runner,
    policy,
    preprocessor,
    postprocessor,
    device,
    model,
    data,
    renderer,
    dataset_config,
    task,
    variation,
    object_x,
    rollout_seed,
    frames,
    fps,
    actuator_ids,
    ctrl_ranges,
    resources,
):
    common.seed_rollout_rngs(
        int(rollout_seed)
    )

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    common.setup_initial_state(
        gen=gen,
        physics=physics,
        model=model,
        data=data,
        task=task,
        variation=variation,
        object_x=float(object_x),
    )

    observation = (
        common.render_observation(
            gen=gen,
            model=model,
            data=data,
            renderer=renderer,
            dataset_config=dataset_config,
        )
    )

    noise_generator = torch.Generator(
        device=device
    )

    noise_generator.manual_seed(
        int(rollout_seed)
    )

    execution_horizon = min(
        policy.config.n_action_steps,
        policy.config.chunk_size,
    )

    physics_rate_hz = (
        1.0
        / float(
            model.opt.timestep
        )
    )

    active_chunk = None
    chunk_cursor = 0
    physics_step_count = 0

    snapshots = []

    for frame_index in range(
        int(frames)
    ):
        snapshots.append(
            capture_state(data)
        )

        if (
            active_chunk is None
            or chunk_cursor
            >= execution_horizon
        ):
            if frame_index != 0:
                observation = (
                    common.render_observation(
                        gen=gen,
                        model=model,
                        data=data,
                        renderer=renderer,
                        dataset_config=(
                            dataset_config
                        ),
                    )
                )

            batch = (
                common.process_observation(
                    observation=observation,
                    preprocessor=preprocessor,
                    device=device,
                    instruction=(
                        task["instruction"]
                    ),
                )
            )

            with torch.inference_mode():
                (
                    raw_chunk,
                    _,
                ) = runner.predict_chunk(
                    batch,
                    policy,
                    noise_generator,
                )

                processed_chunk = (
                    postprocessor(
                        raw_chunk.clone()
                    )
                )

            active_chunk = (
                processed_chunk[0]
                .detach()
                .cpu()
                .numpy()
                .astype(
                    np.float32
                )
            )

            if (
                active_chunk.ndim != 2
                or active_chunk.shape[1] != 6
            ):
                raise RuntimeError(
                    "Unexpected source chunk shape: "
                    f"{active_chunk.shape}"
                )

            chunk_cursor = 0

        raw_action = (
            active_chunk[
                chunk_cursor
            ]
            .copy()
        )

        chunk_cursor += 1

        applied_action = np.clip(
            raw_action,
            ctrl_ranges[:, 0],
            ctrl_ranges[:, 1],
        )

        for actuator, value in zip(
            actuator_ids,
            applied_action,
            strict=True,
        ):
            data.ctrl[
                int(actuator)
            ] = float(value)

        target_steps = round(
            (
                frame_index
                + 1
            )
            * physics_rate_hz
            / fps
        )

        contact_seen = False

        while (
            physics_step_count
            < target_steps
        ):
            mujoco.mj_step(
                model,
                data,
            )

            physics_step_count += 1

            if has_object_gripper_contact(
                data,
                resources,
            ):
                contact_seen = True
                break

        if contact_seen:
            return (
                snapshots,
                frame_index,
            )

        if (
            not np.isfinite(
                data.qpos
            ).all()
            or not np.isfinite(
                data.qvel
            ).all()
        ):
            raise RuntimeError(
                "Simulation became non-finite."
            )

    return (
        snapshots,
        None,
    )


def render_counterfactual(
    *,
    gen,
    physics,
    model,
    data,
    renderer,
    dataset_config,
    snapshot,
    object_x,
):
    restore_state(
        model,
        data,
        snapshot,
    )

    set_only_object_x(
        model,
        data,
        physics,
        object_x,
    )

    return common.render_observation(
        gen=gen,
        model=model,
        data=data,
        renderer=renderer,
        dataset_config=dataset_config,
    )


def write_rows(
    path: Path,
    rows,
):
    rows = list(rows)

    if not rows:
        path.write_text(
            "",
            encoding="utf-8",
        )
        return

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(rows)


def export_inputs(args):
    (
        design,
        task,
        dataset_config,
        variations,
    ) = load_design(
        args.protocol
    )

    output_root = (
        args.output_dir.resolve()
    )

    inputs_dir = (
        output_root
        / "inputs"
    )

    if (
        output_root.exists()
        and any(
            output_root.iterdir()
        )
        and not args.overwrite
    ):
        raise RuntimeError(
            "Split output already non-empty: "
            f"{output_root}"
        )

    inputs_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    common.configure_deterministic_inference()

    import evaluate_smolvla_precision_place_direct_response_v3 as runner

    device = torch.device(
        "cuda"
    )

    gen = common.load_script_module(
        "phase_split_generator",
        common.GENERATOR_PATH,
    )

    physics = common.load_script_module(
        "phase_split_physics",
        common.PHYSICS_PATH,
    )

    model = mujoco.MjModel.from_xml_path(
        str(
            ROOT
            / design[
                "scene"
            ][
                "path"
            ]
        )
    )

    model.vis.quality.offsamples = int(
        design[
            "render"
        ][
            "offsamples"
        ]
    )

    data = mujoco.MjData(
        model
    )

    renderer = mujoco.Renderer(
        model,
        height=int(
            dataset_config[
                "images"
            ][
                "height"
            ]
        ),
        width=int(
            dataset_config[
                "images"
            ][
                "width"
            ]
        ),
    )

    (
        actuator_ids,
        ctrl_ranges,
    ) = (
        common.actuator_ids_and_ranges(
            gen=gen,
            physics=physics,
            model=model,
        )
    )

    resources = (
        common.precision_resources(
            model,
            physics,
        )
    )

    checkpoint = (
        ROOT
        / design[
            "source_rollout"
        ][
            "checkpoint"
        ]
    ).resolve()

    (
        policy,
        preprocessor,
        postprocessor,
        model_sha,
    ) = runner.load_policy(
        SimpleNamespace(
            checkpoint=checkpoint
        ),
        device,
    )

    response_seeds = [
        int(x)
        for x
        in design[
            "counterfactual_response"
        ][
            "noise_seeds"
        ]
    ]

    noise_index = []

    for seed in response_seeds:
        generator = torch.Generator(
            device=device
        )

        generator.manual_seed(
            seed
        )

        noise = torch.randn(
            (
                1,
                policy.config.chunk_size,
                policy.config.max_action_dim,
            ),
            generator=generator,
            device=device,
            dtype=torch.float32,
        )

        noise_array = (
            noise
            .detach()
            .cpu()
            .numpy()
        )

        noise_path = (
            inputs_dir
            / f"noise_seed{seed}.npy"
        )

        np.save(
            noise_path,
            noise_array,
        )

        noise_index.append(
            {
                "response_seed":
                    seed,
                "file":
                    noise_path.name,
                "shape":
                    list(
                        noise_array.shape
                    ),
                "sha256":
                    sha256_array(
                        noise_array
                    ),
            }
        )

    source_x = float(
        design[
            "source_rollout"
        ][
            "object_x_m"
        ]
    )

    x0, x1 = [
        float(x)
        for x
        in design[
            "counterfactual_response"
        ][
            "object_x_m"
        ]
    ]

    rollout_seeds = [
        int(x)
        for x
        in design[
            "source_rollout"
        ][
            "policy_noise_seeds"
        ]
    ]

    frames = int(
        design[
            "source_rollout"
        ][
            "frames"
        ]
    )

    fps = float(
        design[
            "source_rollout"
        ][
            "fps"
        ]
    )

    top_key = (
        dataset_config[
            "cameras"
        ][
            "top"
        ][
            "lerobot_key"
        ]
    )

    wrist_key = (
        dataset_config[
            "cameras"
        ][
            "wrist"
        ][
            "lerobot_key"
        ]
    )

    index_rows = []
    invalid_rows = []

    try:
        for variation in variations:
            variation_id = str(
                variation["id"]
            )

            for rollout_seed in rollout_seeds:
                (
                    snapshots,
                    first_contact_frame,
                ) = collect_precontact_snapshots(
                    gen=gen,
                    physics=physics,
                    runner=runner,
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    device=device,
                    model=model,
                    data=data,
                    renderer=renderer,
                    dataset_config=(
                        dataset_config
                    ),
                    task=task,
                    variation=variation,
                    object_x=source_x,
                    rollout_seed=(
                        rollout_seed
                    ),
                    frames=frames,
                    fps=fps,
                    actuator_ids=(
                        actuator_ids
                    ),
                    ctrl_ranges=ctrl_ranges,
                    resources=resources,
                )

                if first_contact_frame is None:
                    invalid_rows.append(
                        {
                            "variation_id":
                                variation_id,
                            "rollout_seed":
                                rollout_seed,
                            "reason":
                                "no_object_gripper_contact",
                        }
                    )

                    print(
                        f"invalid {variation_id} "
                        f"seed={rollout_seed} "
                        "no_contact",
                        flush=True,
                    )

                    continue

                phases = phase_indices(
                    first_contact_frame
                )

                if phases is None:
                    invalid_rows.append(
                        {
                            "variation_id":
                                variation_id,
                            "rollout_seed":
                                rollout_seed,
                            "reason":
                                "diagnostic_invalid_precontact_span",
                            "first_contact_frame":
                                first_contact_frame,
                        }
                    )

                    continue

                for phase, frame_index in phases.items():
                    snapshot = (
                        snapshots[
                            frame_index
                        ]
                    )

                    observations = []

                    for object_x in (
                        x0,
                        x1,
                    ):
                        observations.append(
                            render_counterfactual(
                                gen=gen,
                                physics=physics,
                                model=model,
                                data=data,
                                renderer=renderer,
                                dataset_config=(
                                    dataset_config
                                ),
                                snapshot=snapshot,
                                object_x=object_x,
                            )
                        )

                    obs0, obs1 = observations

                    state0 = np.asarray(
                        obs0[
                            "observation.state"
                        ],
                        dtype=np.float32,
                    )

                    state1 = np.asarray(
                        obs1[
                            "observation.state"
                        ],
                        dtype=np.float32,
                    )

                    if not np.array_equal(
                        state0,
                        state1,
                    ):
                        raise RuntimeError(
                            "Robot observation.state "
                            "changed across x pair."
                        )

                    filename = (
                        f"{variation_id}"
                        f"__r{rollout_seed}"
                        f"__{phase}.npz"
                    )

                    path = (
                        inputs_dir
                        / filename
                    )

                    np.savez_compressed(
                        path,
                        state_x0=state0,
                        top_x0=np.asarray(
                            obs0[top_key],
                            dtype=np.uint8,
                        ),
                        wrist_x0=np.asarray(
                            obs0[wrist_key],
                            dtype=np.uint8,
                        ),
                        state_x1=state1,
                        top_x1=np.asarray(
                            obs1[top_key],
                            dtype=np.uint8,
                        ),
                        wrist_x1=np.asarray(
                            obs1[wrist_key],
                            dtype=np.uint8,
                        ),
                    )

                    index_rows.append(
                        {
                            "variation_id":
                                variation_id,
                            "rollout_seed":
                                rollout_seed,
                            "phase":
                                phase,
                            "frame_index":
                                frame_index,
                            "first_contact_frame":
                                first_contact_frame,
                            "precontact_T":
                                first_contact_frame,
                            "file":
                                filename,
                            "state_sha256":
                                sha256_array(
                                    state0
                                ),
                            "top_x0_sha256":
                                sha256_array(
                                    obs0[top_key]
                                ),
                            "top_x1_sha256":
                                sha256_array(
                                    obs1[top_key]
                                ),
                            "wrist_x0_sha256":
                                sha256_array(
                                    obs0[wrist_key]
                                ),
                            "wrist_x1_sha256":
                                sha256_array(
                                    obs1[wrist_key]
                                ),
                        }
                    )

                    print(
                        f"exported {variation_id} "
                        f"seed={rollout_seed} "
                        f"{phase} "
                        f"frame={frame_index}",
                        flush=True,
                    )

    finally:
        renderer.close()

    write_rows(
        inputs_dir
        / "snapshot_index.csv",
        index_rows,
    )

    write_rows(
        inputs_dir
        / "invalid_trials.csv",
        invalid_rows,
    )

    write_rows(
        inputs_dir
        / "noise_index.csv",
        noise_index,
    )

    manifest = {
        "stage":
            "export-inputs",
        "protocol":
            str(
                args.protocol.resolve()
            ),
        "source_checkpoint":
            str(checkpoint),
        "source_model_state_sha256":
            model_sha,
        "source_model":
            "smolvla_matched_control",
        "source_object_x_m":
            source_x,
        "counterfactual_x_m":
            [
                x0,
                x1,
            ],
        "rollout_seeds":
            rollout_seeds,
        "response_seeds":
            response_seeds,
        "variation_ids": [
            str(v["id"])
            for v in variations
        ],
        "valid_snapshot_count":
            len(index_rows),
        "invalid_source_trial_count":
            len(invalid_rows),
        "chunk_size":
            int(
                policy.config.chunk_size
            ),
        "max_action_dim":
            int(
                policy.config.max_action_dim
            ),
        "noise_saved_once_and_reused":
            True,
    }

    (
        inputs_dir
        / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "EXPORT INPUTS: PASS",
        flush=True,
    )


def build_observation(
    payload,
    *,
    side,
    dataset_config,
):
    return {
        "observation.state":
            np.asarray(
                payload[
                    f"state_{side}"
                ],
                dtype=np.float32,
            ),
        dataset_config[
            "cameras"
        ][
            "top"
        ][
            "lerobot_key"
        ]:
            np.asarray(
                payload[
                    f"top_{side}"
                ],
                dtype=np.uint8,
            ),
        dataset_config[
            "cameras"
        ][
            "wrist"
        ][
            "lerobot_key"
        ]:
            np.asarray(
                payload[
                    f"wrist_{side}"
                ],
                dtype=np.uint8,
            ),
    }


def infer_one(
    *,
    policy,
    preprocessor,
    postprocessor,
    device,
    observation,
    instruction,
    noise_array,
    seed,
):
    common.seed_rollout_rngs(
        int(seed)
    )

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    batch = common.process_observation(
        observation=observation,
        preprocessor=preprocessor,
        device=device,
        instruction=instruction,
    )

    noise = (
        torch.from_numpy(
            np.asarray(
                noise_array,
                dtype=np.float32,
            )
        )
        .to(device=device)
    )

    with torch.inference_mode():
        raw = (
            policy.predict_action_chunk(
                batch,
                noise=noise,
            )
        )

        processed = (
            postprocessor(
                raw.clone()
            )
        )

    chunk = (
        processed[0]
        .detach()
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if (
        chunk.ndim != 2
        or chunk.shape[1] != 6
    ):
        raise RuntimeError(
            f"Unexpected action shape: "
            f"{chunk.shape}"
        )

    if not np.isfinite(
        chunk
    ).all():
        raise RuntimeError(
            "Non-finite action chunk."
        )

    return chunk


def infer_model(args):
    (
        design,
        task,
        dataset_config,
        _,
    ) = load_design(
        args.protocol
    )

    output_root = (
        args.output_dir.resolve()
    )

    inputs_dir = (
        output_root
        / "inputs"
    )

    manifest_path = (
        inputs_dir
        / "manifest.json"
    )

    if not manifest_path.exists():
        raise RuntimeError(
            "export-inputs stage has not run."
        )

    input_manifest = json.loads(
        manifest_path.read_text(
            encoding="utf-8"
        )
    )

    common.configure_deterministic_inference()

    device = torch.device(
        "cuda"
    )

    if args.model == "student":
        import evaluate_smolvla_precision_place_direct_response_v3 as runner

        checkpoint = (
            ROOT
            / design[
                "models"
            ][
                "student"
            ][
                "checkpoint"
            ]
        ).resolve()

    else:
        import evaluate_pi05_precision_place_v2_no_msaa as runner

        checkpoint = (
            ROOT
            / design[
                "models"
            ][
                "teacher"
            ][
                "checkpoint"
            ]
        ).resolve()

    (
        policy,
        preprocessor,
        postprocessor,
        model_sha,
    ) = runner.load_policy(
        SimpleNamespace(
            checkpoint=checkpoint
        ),
        device,
    )

    if (
        int(policy.config.chunk_size)
        != int(
            input_manifest[
                "chunk_size"
            ]
        )
    ):
        raise RuntimeError(
            "chunk_size mismatch."
        )

    if (
        int(
            policy.config.max_action_dim
        )
        != int(
            input_manifest[
                "max_action_dim"
            ]
        )
    ):
        raise RuntimeError(
            "max_action_dim mismatch."
        )

    with (
        inputs_dir
        / "snapshot_index.csv"
    ).open(
        encoding="utf-8"
    ) as f:
        snapshot_rows = list(
            csv.DictReader(f)
        )

    response_seeds = [
        int(x)
        for x
        in design[
            "counterfactual_response"
        ][
            "noise_seeds"
        ]
    ]

    output_csv = (
        output_root
        / f"{args.model}_response_rows.csv"
    )

    fields = [
        "model",
        "variation_id",
        "rollout_seed",
        "phase",
        "frame_index",
        "first_contact_frame",
        "response_seed",
        "noise_sha256",
        "action_step",
        "joint_index",
        "joint",
        "action_x240",
        "action_x260",
        "response",
    ]

    with output_csv.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for snapshot_row in snapshot_rows:
            payload = np.load(
                inputs_dir
                / snapshot_row["file"]
            )

            obs0 = build_observation(
                payload,
                side="x0",
                dataset_config=(
                    dataset_config
                ),
            )

            obs1 = build_observation(
                payload,
                side="x1",
                dataset_config=(
                    dataset_config
                ),
            )

            for response_seed in response_seeds:
                noise_array = np.load(
                    inputs_dir
                    / (
                        f"noise_seed"
                        f"{response_seed}.npy"
                    )
                )

                noise_hash = (
                    sha256_array(
                        noise_array
                    )
                )

                action0 = infer_one(
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    device=device,
                    observation=obs0,
                    instruction=(
                        task["instruction"]
                    ),
                    noise_array=noise_array,
                    seed=response_seed,
                )

                action1 = infer_one(
                    policy=policy,
                    preprocessor=preprocessor,
                    postprocessor=postprocessor,
                    device=device,
                    observation=obs1,
                    instruction=(
                        task["instruction"]
                    ),
                    noise_array=noise_array,
                    seed=response_seed,
                )

                response = (
                    action1
                    - action0
                )

                for step in range(
                    response.shape[0]
                ):
                    for joint in range(
                        response.shape[1]
                    ):
                        writer.writerow(
                            {
                                "model":
                                    args.model,
                                "variation_id":
                                    snapshot_row[
                                        "variation_id"
                                    ],
                                "rollout_seed":
                                    snapshot_row[
                                        "rollout_seed"
                                    ],
                                "phase":
                                    snapshot_row[
                                        "phase"
                                    ],
                                "frame_index":
                                    snapshot_row[
                                        "frame_index"
                                    ],
                                "first_contact_frame":
                                    snapshot_row[
                                        "first_contact_frame"
                                    ],
                                "response_seed":
                                    response_seed,
                                "noise_sha256":
                                    noise_hash,
                                "action_step":
                                    step,
                                "joint_index":
                                    joint,
                                "joint":
                                    ACTION_NAMES[
                                        joint
                                    ],
                                "action_x240":
                                    float(
                                        action0[
                                            step,
                                            joint
                                        ]
                                    ),
                                "action_x260":
                                    float(
                                        action1[
                                            step,
                                            joint
                                        ]
                                    ),
                                "response":
                                    float(
                                        response[
                                            step,
                                            joint
                                        ]
                                    ),
                            }
                        )

                print(
                    f"{args.model} "
                    f"{snapshot_row['variation_id']} "
                    f"rollout={snapshot_row['rollout_seed']} "
                    f"{snapshot_row['phase']} "
                    f"response_seed={response_seed}",
                    flush=True,
                )

    model_manifest = {
        "model":
            args.model,
        "checkpoint":
            str(checkpoint),
        "model_state_sha256":
            model_sha,
        "response_seeds":
            response_seeds,
        "exact_saved_noise_reused_for_x_pair":
            True,
        "response_csv":
            str(output_csv),
    }

    (
        output_root
        / f"{args.model}_manifest.json"
    ).write_text(
        json.dumps(
            model_manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        f"INFER {args.model.upper()}: PASS",
        flush=True,
    )


def read_response_csv(path):
    values = {}

    with path.open(
        encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            key = (
                row["variation_id"],
                int(row["rollout_seed"]),
                row["phase"],
                int(row["response_seed"]),
                int(row["action_step"]),
                int(row["joint_index"]),
            )

            if key in values:
                raise RuntimeError(
                    f"Duplicate response key: {key}"
                )

            values[key] = float(
                row["response"]
            )

    return values


def aggregate(args):
    (
        design,
        _,
        _,
        _,
    ) = load_design(
        args.protocol
    )

    output_root = (
        args.output_dir.resolve()
    )

    student_path = (
        output_root
        / "student_response_rows.csv"
    )

    teacher_path = (
        output_root
        / "teacher_response_rows.csv"
    )

    if not student_path.exists():
        raise RuntimeError(
            "Student inference missing."
        )

    if not teacher_path.exists():
        raise RuntimeError(
            "Teacher inference missing."
        )

    student = read_response_csv(
        student_path
    )

    teacher = read_response_csv(
        teacher_path
    )

    if set(student) != set(teacher):
        only_student = (
            set(student)
            - set(teacher)
        )

        only_teacher = (
            set(teacher)
            - set(student)
        )

        raise RuntimeError(
            "Teacher/student keys differ. "
            f"student_only={len(only_student)} "
            f"teacher_only={len(only_teacher)}"
        )

    response_seeds = [
        int(x)
        for x
        in design[
            "counterfactual_response"
        ][
            "noise_seeds"
        ]
    ]

    phases = [
        "t0",
        "t1",
        "t2",
        "t3",
    ]

    summary_rows = []
    errors = {}
    snrs = {}

    for phase in phases:
        phase_keys = [
            key
            for key in teacher
            if key[2] == phase
        ]

        if not phase_keys:
            raise RuntimeError(
                f"No rows for phase {phase}"
            )

        teacher_values = [
            teacher[key]
            for key in phase_keys
        ]

        student_values = [
            student[key]
            for key in phase_keys
        ]

        error_values = [
            student[key]
            - teacher[key]
            for key in phase_keys
        ]

        error = rms(
            error_values
        )

        errors[phase] = error

        per_source = defaultdict(
            dict
        )

        for key in phase_keys:
            (
                variation_id,
                rollout_seed,
                _phase,
                response_seed,
                action_step,
                joint_index,
            ) = key

            source_key = (
                variation_id,
                rollout_seed,
                action_step,
                joint_index,
            )

            per_source[
                source_key
            ][
                response_seed
            ] = teacher[key]

        signal_values = []
        noise_values = []

        for source_key, by_seed in (
            per_source.items()
        ):
            if set(by_seed) != set(
                response_seeds
            ):
                raise RuntimeError(
                    "Incomplete teacher seed bundle: "
                    f"{source_key}"
                )

            values = np.asarray(
                [
                    by_seed[seed]
                    for seed
                    in response_seeds
                ],
                dtype=np.float64,
            )

            mean_value = float(
                np.mean(values)
            )

            signal_values.append(
                mean_value
            )

            noise_values.extend(
                (
                    values
                    - mean_value
                ).tolist()
            )

        teacher_signal = rms(
            signal_values
        )

        teacher_noise = rms(
            noise_values
        )

        if teacher_noise == 0.0:
            teacher_snr = (
                math.inf
                if teacher_signal > 0.0
                else 0.0
            )
        else:
            teacher_snr = (
                teacher_signal
                / teacher_noise
            )

        snrs[phase] = float(
            teacher_snr
        )

        if phase == "t0":
            ratio = 1.0
        elif errors["t0"] == 0.0:
            ratio = (
                math.inf
                if error > 0.0
                else 1.0
            )
        else:
            ratio = (
                error
                / errors["t0"]
            )

        chunk_keys = {
            (
                key[0],
                key[1],
                key[3],
            )
            for key
            in phase_keys
        }

        summary_rows.append(
            {
                "phase":
                    phase,
                "teacher_response_rms":
                    rms(
                        teacher_values
                    ),
                "student_response_rms":
                    rms(
                        student_values
                    ),
                "teacher_student_error_rms":
                    error,
                "teacher_signal_rms":
                    teacher_signal,
                "teacher_noise_rms":
                    teacher_noise,
                "teacher_snr":
                    teacher_snr,
                "error_ratio_vs_t0":
                    ratio,
                "paired_chunk_count":
                    len(chunk_keys),
                "paired_scalar_count":
                    len(phase_keys),
            }
        )

    # Confirmation phase is fixed from the discovery result.
    # Do not re-select the largest late-phase error on fresh data.
    selected = "t3"

    ratio_threshold = float(
        design[
            "gate"
        ][
            "late_error_ratio_min"
        ]
    )

    snr_threshold = float(
        design[
            "gate"
        ][
            "teacher_snr_min"
        ]
    )

    if errors["t0"] == 0.0:
        selected_ratio = (
            math.inf
            if errors[selected] > 0.0
            else 1.0
        )
    else:
        selected_ratio = (
            errors[selected]
            / errors["t0"]
        )

    phase_growth_pass = (
        errors[selected]
        >= (
            ratio_threshold
            * errors["t0"]
        )
    )

    teacher_snr_pass = (
        snrs[selected]
        >= snr_threshold
    )

    gate_pass = bool(
        phase_growth_pass
        and teacher_snr_pass
    )

    diagnostic = {
        "selected_late_phase":
            selected,
        "E0":
            errors["t0"],
        "selected_late_E":
            errors[selected],
        "selected_late_error_ratio":
            selected_ratio,
        "selected_late_teacher_snr":
            snrs[selected],
        "phase_growth_threshold":
            ratio_threshold,
        "teacher_snr_threshold":
            snr_threshold,
        "phase_growth_pass":
            bool(
                phase_growth_pass
            ),
        "teacher_snr_pass":
            bool(
                teacher_snr_pass
            ),
        "gate_pass":
            gate_pass,
        "decision": (
            "CONFIRM_PHASE_RESPONSE_DIRECTION"
            if gate_pass
            else
            "STOP_PHASE_RESPONSE_DIRECTION"
        ),
    }

    write_rows(
        output_root
        / "phase_response_summary.csv",
        summary_rows,
    )

    (
        output_root
        / "diagnostic_summary.json"
    ).write_text(
        json.dumps(
            diagnostic,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    combined = (
        output_root
        / "phase_response_rows.csv"
    )

    with combined.open(
        "w",
        encoding="utf-8",
    ) as out:
        first = True

        for path in (
            student_path,
            teacher_path,
        ):
            with path.open(
                encoding="utf-8"
            ) as source:
                for line_index, line in enumerate(
                    source
                ):
                    if (
                        not first
                        and line_index == 0
                    ):
                        continue

                    out.write(line)

            first = False

    print()
    print(
        "=== PHASE RESPONSE CONFIRMATION ==="
    )

    for row in summary_rows:
        print(
            f"{row['phase']} "
            f"E={row['teacher_student_error_rms']:.6f} "
            f"ratio={row['error_ratio_vs_t0']:.3f} "
            f"teacher_snr={row['teacher_snr']:.3f}"
        )

    print()
    print(
        "selected late phase:",
        selected,
    )

    print(
        "gate pass:",
        gate_pass,
    )

    print(
        "decision:",
        diagnostic["decision"],
    )


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "stage",
        choices=[
            "export-inputs",
            "infer",
            "aggregate",
        ],
    )

    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--model",
        choices=[
            "student",
            "teacher",
        ],
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.stage == "infer"
        and args.model is None
    ):
        parser.error(
            "--model is required for infer"
        )

    return args


def main():
    args = parse_args()

    if args.stage == "export-inputs":
        export_inputs(args)

    elif args.stage == "infer":
        infer_model(args)

    else:
        aggregate(args)


if __name__ == "__main__":
    main()
