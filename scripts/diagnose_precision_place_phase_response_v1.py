#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

# MuJoCo must select the headless EGL backend before
# mujoco/OpenGL is imported. This affects rendering setup
# only; no diagnostic condition or numerical protocol changes.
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
    sys.path.insert(
        0,
        str(SCRIPTS),
    )

import precision_place_eval_direct_response_v3_common as common
import evaluate_smolvla_precision_place_direct_response_v3 as smolvla_runner
import evaluate_pi05_precision_place_v2_no_msaa as pi05_runner


DEFAULT_PROTOCOL = (
    ROOT
    / "configs/evaluation/"
    "precision_place_phase_response_diagnostic_v1.yaml"
)

ACTION_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--variation-ids",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--rollout-seeds",
        type=int,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--response-seeds",
        type=int,
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    return parser.parse_args()


def load_design(path):
    path = path.resolve()

    design = yaml.safe_load(
        path.read_text(
            encoding="utf-8",
        )
    )

    if (
        design["id"]
        != "precision_place_phase_response_diagnostic_v1"
    ):
        raise RuntimeError(
            "Unexpected diagnostic protocol id."
        )

    if not bool(design["frozen"]):
        raise RuntimeError(
            "Diagnostic protocol must be frozen."
        )

    task = common.load_yaml(
        ROOT
        / design["task"]["path"]
    )["task"]

    dataset_config = (
        common.load_yaml(
            ROOT
            / design["dataset"]["path"]
        )
    )

    if (
        task["instruction"]
        != dataset_config["task"]
    ):
        raise RuntimeError(
            "Task and dataset instructions differ."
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
            encoding="utf-8",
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
        for v
        in variations
    ]

    if actual_ids != expected_ids:
        raise RuntimeError(
            "Variation fixture IDs differ "
            "from frozen protocol."
        )

    expected_seed = int(
        design[
            "source_rollout"
        ][
            "variations"
        ][
            "fixture_seed"
        ]
    )

    if (
        int(
            fixture[
                "sampling"
            ][
                "seed"
            ]
        )
        != expected_seed
    ):
        raise RuntimeError(
            "Variation fixture seed mismatch."
        )

    return (
        design,
        task,
        dataset_config,
        variations,
    )


def choose_variations(
    all_variations,
    requested,
):
    if requested is None:
        return all_variations

    wanted = set(requested)

    selected = [
        v
        for v
        in all_variations
        if str(v["id"]) in wanted
    ]

    missing = (
        wanted
        - {
            str(v["id"])
            for v
            in selected
        }
    )

    if missing:
        raise RuntimeError(
            f"Unknown variation IDs: "
            f"{sorted(missing)}"
        )

    return selected


def has_object_gripper_contact(
    data,
    resources,
):
    object_geoms = (
        resources[
            "object_geom_ids"
        ]
    )

    gripper_geoms = (
        resources[
            "gripper_geom_ids"
        ]
    )

    for contact_index in range(
        int(data.ncon)
    ):
        contact = (
            data.contact[
                contact_index
            ]
        )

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
    snap,
):
    data.qpos[:] = snap["qpos"]
    data.qvel[:] = snap["qvel"]

    if model.na > 0:
        data.act[:] = snap["act"]

    data.ctrl[:] = snap["ctrl"]
    data.time = float(
        snap["time"]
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

    adr = int(
        model.jnt_qposadr[
            joint_id
        ]
    )

    qpos = data.qpos.copy()

    position = (
        qpos[
            adr:
            adr + 3
        ]
        .copy()
    )

    # Preserve y/z and orientation.
    # Only object x is changed.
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
            dataset_config=(
                dataset_config
            ),
        )
    )

    noise_generator = (
        torch.Generator(
            device=device
        )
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
        # Snapshot is taken at the
        # beginning of the policy frame.
        snapshots.append(
            capture_state(
                data
            )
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
                        task[
                            "instruction"
                        ]
                    ),
                )
            )

            with torch.inference_mode():
                (
                    raw_chunk,
                    _,
                ) = (
                    smolvla_runner
                    .predict_chunk(
                        batch,
                        policy,
                        noise_generator,
                    )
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

            expected_shape = (
                policy.config.chunk_size,
                6,
            )

            if (
                active_chunk.shape
                != expected_shape
            ):
                raise RuntimeError(
                    "Unexpected source chunk "
                    f"shape: {active_chunk.shape}"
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

            if (
                has_object_gripper_contact(
                    data,
                    resources,
                )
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
                "Simulation became non-finite "
                f"at frame={frame_index}"
            )

    return (
        snapshots,
        None,
    )


def infer_fixed_chunk(
    *,
    policy,
    preprocessor,
    postprocessor,
    device,
    observation,
    instruction,
    response_seed,
):
    common.seed_rollout_rngs(
        int(response_seed)
    )

    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    batch = (
        common.process_observation(
            observation=observation,
            preprocessor=preprocessor,
            device=device,
            instruction=instruction,
        )
    )

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(
        int(response_seed)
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
        .astype(
            np.float32
        )
    )

    expected_shape = (
        policy.config.chunk_size,
        6,
    )

    if chunk.shape != expected_shape:
        raise RuntimeError(
            "Unexpected fixed chunk shape: "
            f"{chunk.shape}"
        )

    if not np.isfinite(
        chunk
    ).all():
        raise RuntimeError(
            "Non-finite fixed-input chunk."
        )

    return (
        chunk,
        common.tensor_sha256(
            noise
        ),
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

    return (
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


def rms(value):
    array = np.asarray(
        value,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(
                    array
                )
            )
        )
    )


def summarize(
    pairs,
    response_seeds,
    gate_ratio,
    gate_snr,
):
    summary_rows = []

    errors = {}
    snrs = {}

    for phase in (
        "t0",
        "t1",
        "t2",
        "t3",
    ):
        teacher_all = []
        student_all = []

        per_source = defaultdict(
            list
        )

        for (
            variation_id,
            rollout_seed,
            row_phase,
            response_seed,
        ), values in pairs.items():

            if row_phase != phase:
                continue

            teacher = (
                values[
                    "teacher"
                ]
            )

            student = (
                values[
                    "student"
                ]
            )

            teacher_all.append(
                teacher
            )

            student_all.append(
                student
            )

            per_source[
                (
                    variation_id,
                    rollout_seed,
                )
            ].append(
                (
                    response_seed,
                    teacher,
                )
            )

        if not teacher_all:
            raise RuntimeError(
                f"No pairs for {phase}"
            )

        teacher_stack = np.stack(
            teacher_all,
            axis=0,
        )

        student_stack = np.stack(
            student_all,
            axis=0,
        )

        error = rms(
            student_stack
            - teacher_stack
        )

        errors[
            phase
        ] = error

        signal_chunks = []
        noise_chunks = []

        for values in (
            per_source.values()
        ):
            values = sorted(
                values,
                key=lambda x: x[0],
            )

            observed_seeds = [
                int(seed)
                for seed, _
                in values
            ]

            if (
                observed_seeds
                != response_seeds
            ):
                raise RuntimeError(
                    "Incomplete teacher "
                    "response-seed bundle."
                )

            stack = np.stack(
                [
                    value
                    for _, value
                    in values
                ],
                axis=0,
            )

            mean_response = (
                np.mean(
                    stack,
                    axis=0,
                )
            )

            signal_chunks.append(
                mean_response
            )

            noise_chunks.append(
                stack
                - mean_response[
                    None,
                    ...
                ]
            )

        teacher_signal = rms(
            np.stack(
                signal_chunks,
                axis=0,
            )
        )

        teacher_noise = rms(
            np.concatenate(
                noise_chunks,
                axis=0,
            )
        )

        if teacher_noise == 0.0:
            if teacher_signal > 0.0:
                teacher_snr = (
                    math.inf
                )
            else:
                teacher_snr = 0.0
        else:
            teacher_snr = (
                teacher_signal
                / teacher_noise
            )

        snrs[
            phase
        ] = float(
            teacher_snr
        )

        if phase == "t0":
            error_ratio = 1.0
        elif errors["t0"] == 0.0:
            error_ratio = (
                math.inf
                if error > 0.0
                else 1.0
            )
        else:
            error_ratio = (
                error
                / errors["t0"]
            )

        summary_rows.append(
            {
                "phase":
                    phase,
                "teacher_response_rms":
                    rms(
                        teacher_stack
                    ),
                "student_response_rms":
                    rms(
                        student_stack
                    ),
                "teacher_student_error_rms":
                    error,
                "teacher_signal_rms":
                    teacher_signal,
                "teacher_noise_rms":
                    teacher_noise,
                "teacher_snr":
                    float(
                        teacher_snr
                    ),
                "error_ratio_vs_t0":
                    float(
                        error_ratio
                    ),
                "paired_response_count":
                    len(
                        teacher_all
                    ),
            }
        )

    selected_late_phase = max(
        (
            "t1",
            "t2",
            "t3",
        ),
        key=lambda phase:
            errors[phase],
    )

    phase_growth_pass = (
        errors[
            selected_late_phase
        ]
        >= (
            gate_ratio
            * errors["t0"]
        )
    )

    teacher_snr_pass = (
        snrs[
            selected_late_phase
        ]
        >= gate_snr
    )

    gate_pass = bool(
        phase_growth_pass
        and teacher_snr_pass
    )

    if errors["t0"] == 0.0:
        selected_ratio = (
            math.inf
            if (
                errors[
                    selected_late_phase
                ]
                > 0.0
            )
            else 1.0
        )
    else:
        selected_ratio = (
            errors[
                selected_late_phase
            ]
            / errors["t0"]
        )

    diagnostic = {
        "selected_late_phase":
            selected_late_phase,
        "E0":
            errors["t0"],
        "selected_late_E":
            errors[
                selected_late_phase
            ],
        "selected_late_error_ratio":
            selected_ratio,
        "selected_late_teacher_snr":
            snrs[
                selected_late_phase
            ],
        "phase_growth_threshold":
            gate_ratio,
        "teacher_snr_threshold":
            gate_snr,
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
            "PROCEED_TO_FRESH_N_CONFIRMATION"
            if gate_pass
            else
            "STOP_PHASE_RESPONSE_DIRECTION"
        ),
    }

    return (
        summary_rows,
        diagnostic,
    )


def write_csv(
    path,
    rows,
):
    if not rows:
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
        writer.writerows(
            rows
        )


def main():
    args = parse_args()

    (
        design,
        task,
        dataset_config,
        all_variations,
    ) = load_design(
        args.protocol
    )

    variations = (
        choose_variations(
            all_variations,
            args.variation_ids,
        )
    )

    rollout_seeds = [
        int(x)
        for x in (
            args.rollout_seeds
            or design[
                "source_rollout"
            ][
                "policy_noise_seeds"
            ]
        )
    ]

    response_seeds = [
        int(x)
        for x in (
            args.response_seeds
            or design[
                "counterfactual_response"
            ][
                "noise_seeds"
            ]
        )
    ]

    print(
        "variations:",
        [
            v["id"]
            for v in variations
        ],
    )

    print(
        "rollout seeds:",
        rollout_seeds,
    )

    print(
        "response seeds:",
        response_seeds,
    )

    if args.check_only:
        print(
            "CHECK ONLY: PASS"
        )
        return

    output_dir = (
        args.output_dir
        or (
            ROOT
            / design[
                "output_dir"
            ]
        )
    ).resolve()

    if (
        output_dir.exists()
        and any(
            output_dir.iterdir()
        )
        and not args.overwrite
    ):
        raise RuntimeError(
            "Output already exists and "
            f"is non-empty: {output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    common.configure_deterministic_inference()

    device = torch.device(
        "cuda"
    )

    gen = common.load_script_module(
        "phase_diag_generator",
        common.GENERATOR_PATH,
    )

    physics = common.load_script_module(
        "phase_diag_physics",
        common.PHYSICS_PATH,
    )

    model = (
        mujoco.MjModel
        .from_xml_path(
            str(
                ROOT
                / design[
                    "scene"
                ][
                    "path"
                ]
            )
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

    student_checkpoint = (
        ROOT
        / design[
            "models"
        ][
            "student"
        ][
            "checkpoint"
        ]
    ).resolve()

    teacher_checkpoint = (
        ROOT
        / design[
            "models"
        ][
            "teacher"
        ][
            "checkpoint"
        ]
    ).resolve()

    student_cfg = (
        SimpleNamespace(
            checkpoint=(
                student_checkpoint
            )
        )
    )

    teacher_cfg = (
        SimpleNamespace(
            checkpoint=(
                teacher_checkpoint
            )
        )
    )

    (
        student,
        student_pre,
        student_post,
        student_sha,
    ) = (
        smolvla_runner
        .load_policy(
            student_cfg,
            device,
        )
    )

    (
        teacher,
        teacher_pre,
        teacher_post,
        teacher_sha,
    ) = (
        pi05_runner
        .load_policy(
            teacher_cfg,
            device,
        )
    )

    if (
        int(
            student.config.chunk_size
        )
        != int(
            teacher.config.chunk_size
        )
    ):
        raise RuntimeError(
            "Teacher/student chunk "
            "sizes differ."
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

    phase_rows = []
    snapshot_rows = []
    invalid_trials = []

    pairs = defaultdict(
        dict
    )

    valid_source_trials = 0

    try:
        for variation in variations:
            variation_id = str(
                variation["id"]
            )

            for rollout_seed in (
                rollout_seeds
            ):
                (
                    snapshots,
                    first_contact_frame,
                ) = (
                    collect_precontact_snapshots(
                        gen=gen,
                        physics=physics,
                        policy=student,
                        preprocessor=(
                            student_pre
                        ),
                        postprocessor=(
                            student_post
                        ),
                        device=device,
                        model=model,
                        data=data,
                        renderer=renderer,
                        dataset_config=(
                            dataset_config
                        ),
                        task=task,
                        variation=(
                            variation
                        ),
                        object_x=(
                            source_x
                        ),
                        rollout_seed=(
                            rollout_seed
                        ),
                        frames=frames,
                        fps=fps,
                        actuator_ids=(
                            actuator_ids
                        ),
                        ctrl_ranges=(
                            ctrl_ranges
                        ),
                        resources=(
                            resources
                        ),
                    )
                )

                if (
                    first_contact_frame
                    is None
                ):
                    invalid_trials.append(
                        {
                            "variation_id":
                                variation_id,
                            "rollout_seed":
                                rollout_seed,
                            "reason":
                                "no_object_gripper_contact",
                        }
                    )

                    continue

                phases = (
                    phase_indices(
                        first_contact_frame
                    )
                )

                if phases is None:
                    invalid_trials.append(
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

                valid_source_trials += 1

                for phase, frame_index in (
                    phases.items()
                ):
                    snap = (
                        snapshots[
                            frame_index
                        ]
                    )

                    snapshot_rows.append(
                        {
                            "variation_id":
                                variation_id,
                            "rollout_seed":
                                rollout_seed,
                            "first_contact_frame":
                                first_contact_frame,
                            "precontact_T":
                                first_contact_frame,
                            "phase":
                                phase,
                            "frame_index":
                                frame_index,
                            "time":
                                snap[
                                    "time"
                                ],
                            "qpos_sha256":
                                common.numpy_sha256(
                                    snap[
                                        "qpos"
                                    ]
                                ),
                            "qvel_sha256":
                                common.numpy_sha256(
                                    snap[
                                        "qvel"
                                    ]
                                ),
                            "act_sha256":
                                common.numpy_sha256(
                                    snap[
                                        "act"
                                    ]
                                ),
                            "ctrl_sha256":
                                common.numpy_sha256(
                                    snap[
                                        "ctrl"
                                    ]
                                ),
                        }
                    )

                    obs0 = (
                        render_counterfactual(
                            gen=gen,
                            physics=physics,
                            model=model,
                            data=data,
                            renderer=renderer,
                            dataset_config=(
                                dataset_config
                            ),
                            snapshot=snap,
                            object_x=x0,
                        )
                    )

                    obs1 = (
                        render_counterfactual(
                            gen=gen,
                            physics=physics,
                            model=model,
                            data=data,
                            renderer=renderer,
                            dataset_config=(
                                dataset_config
                            ),
                            snapshot=snap,
                            object_x=x1,
                        )
                    )

                    state0_hash = (
                        common.numpy_sha256(
                            obs0[
                                "observation.state"
                            ]
                        )
                    )

                    state1_hash = (
                        common.numpy_sha256(
                            obs1[
                                "observation.state"
                            ]
                        )
                    )

                    if (
                        state0_hash
                        != state1_hash
                    ):
                        raise RuntimeError(
                            "Robot state changed "
                            "across x pair."
                        )

                    for response_seed in (
                        response_seeds
                    ):
                        for (
                            model_name,
                            policy,
                            preprocessor,
                            postprocessor,
                        ) in (
                            (
                                "teacher",
                                teacher,
                                teacher_pre,
                                teacher_post,
                            ),
                            (
                                "student",
                                student,
                                student_pre,
                                student_post,
                            ),
                        ):
                            (
                                action0,
                                noise0_hash,
                            ) = (
                                infer_fixed_chunk(
                                    policy=policy,
                                    preprocessor=(
                                        preprocessor
                                    ),
                                    postprocessor=(
                                        postprocessor
                                    ),
                                    device=device,
                                    observation=obs0,
                                    instruction=(
                                        task[
                                            "instruction"
                                        ]
                                    ),
                                    response_seed=(
                                        response_seed
                                    ),
                                )
                            )

                            (
                                action1,
                                noise1_hash,
                            ) = (
                                infer_fixed_chunk(
                                    policy=policy,
                                    preprocessor=(
                                        preprocessor
                                    ),
                                    postprocessor=(
                                        postprocessor
                                    ),
                                    device=device,
                                    observation=obs1,
                                    instruction=(
                                        task[
                                            "instruction"
                                        ]
                                    ),
                                    response_seed=(
                                        response_seed
                                    ),
                                )
                            )

                            if (
                                noise0_hash
                                != noise1_hash
                            ):
                                raise RuntimeError(
                                    "Counterfactual "
                                    "pair noise differs."
                                )

                            response = (
                                action1
                                - action0
                            )

                            key = (
                                variation_id,
                                rollout_seed,
                                phase,
                                response_seed,
                            )

                            pairs[
                                key
                            ][
                                model_name
                            ] = response

                            for step in range(
                                response.shape[0]
                            ):
                                for joint in range(
                                    response.shape[1]
                                ):
                                    phase_rows.append(
                                        {
                                            "model":
                                                model_name,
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
                                            "response_seed":
                                                response_seed,
                                            "noise_sha256":
                                                noise0_hash,
                                            "observation_state_sha256":
                                                state0_hash,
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
                        f"done {variation_id} "
                        f"rollout_seed={rollout_seed} "
                        f"{phase} "
                        f"frame={frame_index}"
                    )

    finally:
        renderer.close()

    complete_pairs = {
        key:
            value
        for key, value
        in pairs.items()
        if set(value)
        == {
            "teacher",
            "student",
        }
    }

    if (
        len(complete_pairs)
        != len(pairs)
    ):
        raise RuntimeError(
            "Incomplete teacher/student pairing."
        )

    (
        summary_rows,
        diagnostic,
    ) = summarize(
        complete_pairs,
        response_seeds=(
            response_seeds
        ),
        gate_ratio=float(
            design[
                "gate"
            ][
                "late_error_ratio_min"
            ]
        ),
        gate_snr=float(
            design[
                "gate"
            ][
                "teacher_snr_min"
            ]
        ),
    )

    write_csv(
        output_dir
        / "phase_response_rows.csv",
        phase_rows,
    )

    write_csv(
        output_dir
        / "snapshot_summary.csv",
        snapshot_rows,
    )

    write_csv(
        output_dir
        / "invalid_trials.csv",
        invalid_trials,
    )

    write_csv(
        output_dir
        / "phase_response_summary.csv",
        summary_rows,
    )

    diagnostic.update(
        {
            "protocol":
                str(
                    args.protocol.resolve()
                ),
            "student_checkpoint":
                str(
                    student_checkpoint
                ),
            "teacher_checkpoint":
                str(
                    teacher_checkpoint
                ),
            "student_model_state_sha256":
                student_sha,
            "teacher_model_state_sha256":
                teacher_sha,
            "valid_source_trials":
                valid_source_trials,
            "invalid_source_trials":
                len(
                    invalid_trials
                ),
            "variation_ids": [
                str(v["id"])
                for v
                in variations
            ],
            "rollout_seeds":
                rollout_seeds,
            "response_seeds":
                response_seeds,
            "counterfactual_object_x_m":
                [
                    x0,
                    x1,
                ],
        }
    )

    (
        output_dir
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

    print()
    print(
        "=== PHASE RESPONSE DIAGNOSTIC ==="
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
        diagnostic[
            "selected_late_phase"
        ],
    )

    print(
        "gate pass:",
        diagnostic[
            "gate_pass"
        ],
    )

    print(
        "decision:",
        diagnostic[
            "decision"
        ],
    )

    print(
        "saved:",
        output_dir,
    )


if __name__ == "__main__":
    main()
