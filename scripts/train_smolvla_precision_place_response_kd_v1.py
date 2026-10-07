#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/training/"
    "precision_place_response_kd_v1_protocol.json"
)

OLD_TRAINER_PATH = (
    ROOT
    / "scripts/"
    "train_smolvla_lprd_poc_v1.py"
)

TASK_TEXT = "Place the object inside the target region."
ROBOT_TYPE = "so101_mujoco"


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--training-data",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--target-key",
        required=True,
    )

    p.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--results-dir",
        type=Path,
        required=True,
    )

    p.add_argument(
        "--validate-only",
        action="store_true",
    )

    return p.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def git_commit() -> str:
    return (
        subprocess.check_output(
            [
                "git",
                "rev-parse",
                "HEAD",
            ],
            cwd=ROOT,
            text=True,
        )
        .strip()
    )


def load_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def load_old_trainer():
    spec = (
        importlib.util
        .spec_from_file_location(
            "lprd_old_trainer",
            OLD_TRAINER_PATH,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not import old trainer."
        )

    module = (
        importlib.util
        .module_from_spec(spec)
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    source_text = OLD_TRAINER_PATH.read_text(
        encoding="utf-8"
    )

    old_task_literal = '"Pick up the object."'

    if source_text.count(old_task_literal) != 1:
        raise RuntimeError(
            "Old helper contains an unexpected number "
            "of hard-coded task strings."
        )

    if module.TASK_TEXT != "Pick up the object.":
        raise RuntimeError(
            "Unexpected TASK_TEXT in old trainer."
        )

    # Reuse the frozen helper implementation while
    # switching its module-level task text to the
    # precision-placement instruction.
    module.TASK_TEXT = TASK_TEXT

    if module.ROBOT_TYPE != ROBOT_TYPE:
        raise RuntimeError(
            "Unexpected ROBOT_TYPE in old trainer."
        )

    required = [
        "set_all_seeds",
        "build_training_batch",
        "count_parameters",
        "save_checkpoint_bundle",
        "reload_and_inference_smoke",
    ]

    for name in required:
        if not hasattr(
            module,
            name,
        ):
            raise RuntimeError(
                f"Old trainer missing {name}"
            )

    return module


def validate_training_data(
    data,
    target_key,
    expected_n,
):
    target_keys = [
        "target_local_matched_control",
        "target_local_pointwise_kd",
        "target_local_response_kd",
    ]

    if target_key not in target_keys:
        raise RuntimeError(
            f"Unexpected target key: {target_key}"
        )

    required = {
        "object_x_m":
            (expected_n,),
        "position_ids":
            (expected_n,),
        "variation_ids":
            (expected_n,),
        "anchor_source_sample_indices":
            (expected_n,),
        "observation_state":
            (expected_n, 6),
        "observation_images_top":
            (
                expected_n,
                480,
                640,
                3,
            ),
        "observation_images_wrist":
            (
                expected_n,
                480,
                640,
                3,
            ),
    }

    for key in target_keys:
        required[key] = (
            expected_n,
            50,
            6,
        )

    for key, expected in (
        required.items()
    ):
        if key not in data.files:
            raise RuntimeError(
                f"Missing key: {key}"
            )

        actual = data[key].shape

        if actual != expected:
            raise RuntimeError(
                f"{key}: expected "
                f"{expected}, got {actual}"
            )

    if expected_n != 60:
        raise RuntimeError(
            "Expected exactly 60 samples."
        )

    xs = data[
        "object_x_m"
    ].astype(np.float64)

    expected_xs = np.asarray(
        (
            [0.255] * 20
            + [0.260] * 20
            + [0.265] * 20
        ),
        dtype=np.float64,
    )

    if not np.allclose(
        xs,
        expected_xs,
        atol=1e-6,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Unexpected local x ordering."
        )

    position_ids = [
        str(x)
        for x in data[
            "position_ids"
        ]
    ]

    expected_position_ids = (
        ["x_m005"] * 20
        + ["anchor"] * 20
        + ["x_p005"] * 20
    )

    if (
        position_ids
        != expected_position_ids
    ):
        raise RuntimeError(
            "Unexpected position-id ordering."
        )

    expected_variations = [
        f"v{i:02d}"
        for i in range(20)
    ]

    for start in [
        0,
        20,
        40,
    ]:
        actual_variations = [
            str(x)
            for x in data[
                "variation_ids"
            ][
                start:
                start + 20
            ]
        ]

        if (
            actual_variations
            != expected_variations
        ):
            raise RuntimeError(
                "Unexpected variation ordering."
            )

    anchor_indices = data[
        "anchor_source_sample_indices"
    ].astype(np.int64)

    expected_anchor_indices = np.tile(
        np.arange(
            40,
            60,
            dtype=np.int64,
        ),
        3,
    )

    if not np.array_equal(
        anchor_indices,
        expected_anchor_indices,
    ):
        raise RuntimeError(
            "Unexpected anchor-source mapping."
        )

    if not np.isfinite(
        data[
            "observation_state"
        ]
    ).all():
        raise RuntimeError(
            "Non-finite observation state."
        )

    for key in target_keys:
        if not np.isfinite(
            data[key]
        ).all():
            raise RuntimeError(
                f"Non-finite target: {key}"
            )

    # Robot state must be identical
    # across the three local x values
    # for the same variation.
    max_state_diff = 0.0

    for i in range(20):
        anchor_state = data[
            "observation_state"
        ][20 + i]

        for index in [
            i,
            40 + i,
        ]:
            diff = float(
                np.max(
                    np.abs(
                        data[
                            "observation_state"
                        ][index]
                        - anchor_state
                    )
                )
            )

            max_state_diff = max(
                max_state_diff,
                diff,
            )

    if max_state_diff > 1e-6:
        raise RuntimeError(
            "Robot state differs across "
            "local x perturbations."
        )

    matched = data[
        "target_local_matched_control"
    ]

    # Same variation must use the
    # same anchor demonstration.
    for i in range(20):
        anchor_demo = matched[
            20 + i
        ]

        if not np.array_equal(
            matched[i],
            anchor_demo,
        ):
            raise RuntimeError(
                "Matched -5 mm target "
                "differs from anchor demo."
            )

        if not np.array_equal(
            matched[40 + i],
            anchor_demo,
        ):
            raise RuntimeError(
                "Matched +5 mm target "
                "differs from anchor demo."
            )

    # Response target at the anchor
    # must remain exactly the demo.
    if not np.array_equal(
        data[
            "target_local_response_kd"
        ][20:40],
        matched[20:40],
    ):
        raise RuntimeError(
            "Response anchor target "
            "is not exactly demo."
        )


def slice_batch(
    batch,
    start,
    end,
    full_n,
):
    out = {}

    for key, value in (
        batch.items()
    ):
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and int(
                value.shape[0]
            ) == full_n
        ):
            out[key] = (
                value[
                    start:end
                ]
            )

        elif (
            isinstance(
                value,
                list,
            )
            and len(value)
            == full_n
        ):
            out[key] = (
                value[
                    start:end
                ]
            )

        else:
            out[key] = value

    return out


def save_checkpoint(
    *,
    old,
    step,
    output_root,
    policy,
    preprocessor,
    postprocessor,
):
    save_dir = (
        output_root
        / "checkpoints"
        / f"{step:06d}"
        / "pretrained_model"
    )

    save_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    old.save_checkpoint_bundle(
        save_dir=save_dir,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )

    return save_dir


def main():
    args = parse_args()

    protocol_preview = load_json(
        PROTOCOL_PATH
    )

    target_modes = protocol_preview[
        "target_modes"
    ]

    if args.target_key not in target_modes:
        raise RuntimeError(
            "Target key is not a frozen KD mode: "
            f"{args.target_key}"
        )

    mode_cfg = target_modes[
        args.target_key
    ]

    run_name = mode_cfg["name"]
    teacher_used = bool(
        mode_cfg["teacher_used"]
    )
    target_definition = str(
        mode_cfg["definition"]
    )

    pointwise_used = (
        args.target_key
        == "target_local_pointwise_kd"
    )

    response_used = (
        args.target_key
        == "target_local_response_kd"
    )

    protocol = (
        load_json(
            PROTOCOL_PATH
        )
    )

    optimization = (
        protocol[
            "optimization"
        ]
    )

    data_cfg = (
        protocol[
            "data"
        ]
    )

    expected_scope = (
        protocol[
            "expected_policy_scope"
        ]
    )

    base_checkpoint = (
        ROOT
        / protocol[
            "base_checkpoint"
        ]
    )

    training_data = (
        args.training_data
        if args.training_data.is_absolute()
        else ROOT
        / args.training_data
    )

    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else ROOT
        / args.output_root
    )

    results_dir = (
        args.results_dir
        if args.results_dir.is_absolute()
        else ROOT
        / args.results_dir
    )

    if not base_checkpoint.is_dir():
        raise RuntimeError(
            f"Missing base checkpoint: "
            f"{base_checkpoint}"
        )

    if not training_data.is_file():
        raise RuntimeError(
            f"Missing training data: "
            f"{training_data}"
        )

    expected_n = int(
        data_cfg[
            "sample_count"
        ]
    )

    effective_batch = int(
        data_cfg[
            "effective_batch_size"
        ]
    )

    micro_batch = int(
        data_cfg[
            "micro_batch_size"
        ]
    )

    accumulation = int(
        data_cfg[
            "gradient_accumulation_steps"
        ]
    )

    if expected_n != 60:
        raise RuntimeError(
            "Expected sample_count=60."
        )

    if effective_batch != expected_n:
        raise RuntimeError(
            "Effective batch must equal "
            "the full 60-sample dataset."
        )

    if (
        micro_batch
        * accumulation
        != effective_batch
    ):
        raise RuntimeError(
            "Micro-batch accumulation "
            "does not equal effective batch."
        )

    max_steps = int(
        optimization[
            "steps"
        ]
    )

    if max_steps != 10:
        raise RuntimeError(
            "Expected frozen steps=10."
        )

    if (
        str(
            optimization[
                "optimizer"
            ]
        ).lower()
        != "adamw"
    ):
        raise RuntimeError(
            "Expected optimizer=adamw."
        )

    if (
        str(
            optimization[
                "scheduler"
            ]
        ).lower()
        != "constant"
    ):
        raise RuntimeError(
            "Expected scheduler=constant."
        )

    if (
        optimization[
            "same_flow_noise_and_time_schedule_for_all_target_modes"
        ]
        is not True
    ):
        raise RuntimeError(
            "Shared flow-noise/time "
            "schedule must remain frozen."
        )

    if (
        data_cfg[
            "same_observations_for_all_three_target_modes"
        ]
        is not True
    ):
        raise RuntimeError(
            "All modes must use the "
            "same observations."
        )

    if (
        data_cfg[
            "full_dataset_per_optimizer_step"
        ]
        is not True
    ):
        raise RuntimeError(
            "Expected full-dataset steps."
        )

    if (
        data_cfg[
            "shuffle"
        ]
        is not False
    ):
        raise RuntimeError(
            "Expected shuffle=false."
        )

    checkpoint_cfg = protocol[
        "checkpoint_selection"
    ]

    checkpoint_steps = [
        int(
            checkpoint_cfg[
                "selected_step"
            ]
        )
    ]

    if checkpoint_steps != [10]:
        raise RuntimeError(
            "Expected frozen checkpoint "
            "step [10]."
        )

    if (
        checkpoint_cfg[
            "save_final_only"
        ]
        is not True
    ):
        raise RuntimeError(
            "Expected save_final_only=true."
        )

    if (
        checkpoint_cfg[
            "no_selection_using_response_kd_rollout_results"
        ]
        is not True
    ):
        raise RuntimeError(
            "Checkpoint-selection firewall "
            "is not frozen."
        )

    training_seed = int(
        optimization[
            "training_seed"
        ]
    )

    old = load_old_trainer()

    with np.load(
        training_data,
        allow_pickle=False,
    ) as data:
        validate_training_data(
            data,
            args.target_key,
            expected_n,
        )

        device = torch.device(
            "cuda"
        )

        old.set_all_seeds(
            training_seed
        )

        policy = (
            SmolVLAPolicy
            .from_pretrained(
                str(
                    base_checkpoint
                )
            )
            .to(device)
        )

        actual_scope = {
            "freeze_vision_encoder":
                bool(
                    policy.config
                    .freeze_vision_encoder
                ),
            "train_expert_only":
                bool(
                    policy.config
                    .train_expert_only
                ),
            "train_state_proj":
                bool(
                    policy.config
                    .train_state_proj
                ),
        }

        if actual_scope != (
            expected_scope
        ):
            raise RuntimeError(
                f"Unexpected trainable "
                f"scope: {actual_scope}"
            )

        (
            preprocessor,
            postprocessor,
        ) = make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=str(
                base_checkpoint
            ),
            preprocessor_overrides={
                "device_processor": {
                    "device": "cuda",
                },
            },
        )

        batch = (
            old.build_training_batch(
                data=data,
                target_key=(
                    args.target_key
                ),
                preprocessor=(
                    preprocessor
                ),
                device=device,
            )
        )

        if (
            int(
                batch[
                    "action"
                ].shape[0]
            )
            != expected_n
        ):
            raise RuntimeError(
                "Processed batch size "
                "mismatch."
            )

        print(
            "processed batch:"
        )

        for key in sorted(
            batch.keys()
        ):
            value = batch[key]

            if torch.is_tensor(
                value
            ):
                print(
                    key,
                    tuple(
                        value.shape
                    ),
                    value.dtype,
                    value.device,
                )

        total_params, trainable_params = (
            old.count_parameters(
                policy
            )
        )

        print()
        print(
            "parameters total:",
            total_params,
        )

        print(
            "parameters trainable:",
            trainable_params,
        )

        if trainable_params <= 0:
            raise RuntimeError(
                "No trainable parameters."
            )

        if args.validate_only:
            print()
            print(
                "PRECISION-PLACE KD "
                "TRAINER VALIDATION PASSED"
            )

            return

        if output_root.exists():
            raise RuntimeError(
                f"Output already exists: "
                f"{output_root}"
            )

        if results_dir.exists():
            raise RuntimeError(
                f"Results already exist: "
                f"{results_dir}"
            )

        output_root.mkdir(
            parents=True,
            exist_ok=False,
        )

        results_dir.mkdir(
            parents=True,
            exist_ok=False,
        )

        parameters = [
            p
            for p in policy.parameters()
            if p.requires_grad
        ]

        optimizer = (
            torch.optim.AdamW(
                parameters,
                lr=float(
                    optimization[
                        "learning_rate"
                    ]
                ),
                betas=tuple(
                    float(x)
                    for x in optimization[
                        "betas"
                    ]
                ),
                eps=float(
                    optimization[
                        "eps"
                    ]
                ),
                weight_decay=float(
                    optimization[
                        "weight_decay"
                    ]
                ),
            )
        )

        grad_clip_norm = float(
            optimization[
                "grad_clip_norm"
            ]
        )

        log_rows = []
        checkpoints = []

        policy.train()

        for zero_step in range(
            max_steps
        ):
            step = (
                zero_step
                + 1
            )

            step_seed = (
                training_seed
                + zero_step
            )

            old.set_all_seeds(
                step_seed
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            full_noise = (
                policy.model
                .sample_noise(
                    (
                        effective_batch,
                        int(
                            policy.config
                            .chunk_size
                        ),
                        int(
                            policy.config
                            .max_action_dim
                        ),
                    ),
                    device,
                )
            )

            full_time = (
                policy.model
                .sample_time(
                    effective_batch,
                    device,
                )
            )

            weighted_loss = 0.0

            for micro_index in (
                range(
                    accumulation
                )
            ):
                start = (
                    micro_index
                    * micro_batch
                )

                end = (
                    start
                    + micro_batch
                )

                micro = (
                    slice_batch(
                        batch,
                        start,
                        end,
                        effective_batch,
                    )
                )

                loss, _ = (
                    policy.forward(
                        micro,
                        noise=(
                            full_noise[
                                start:end
                            ]
                        ),
                        time=(
                            full_time[
                                start:end
                            ]
                        ),
                    )
                )

                if not (
                    torch.isfinite(
                        loss
                    )
                ):
                    raise RuntimeError(
                        f"Non-finite loss "
                        f"at step {step}, "
                        f"micro "
                        f"{micro_index}"
                    )

                weight = (
                    micro_batch
                    / effective_batch
                )

                (
                    loss
                    * weight
                ).backward()

                weighted_loss += (
                    float(
                        loss.detach()
                        .cpu()
                    )
                    * weight
                )

            grad_norm = (
                torch.nn.utils
                .clip_grad_norm_(
                    parameters,
                    grad_clip_norm,
                    error_if_nonfinite=True,
                )
            )

            optimizer.step()

            row = {
                "step":
                    step,
                "step_seed":
                    step_seed,
                "loss":
                    weighted_loss,
                "grad_norm":
                    float(
                        grad_norm
                        .detach()
                        .cpu()
                        if torch.is_tensor(
                            grad_norm
                        )
                        else grad_norm
                    ),
                "learning_rate":
                    float(
                        optimizer
                        .param_groups[0][
                            "lr"
                        ]
                    ),
            }

            log_rows.append(
                row
            )

            if (
                step == 1
                or step % 25 == 0
            ):
                print(
                    f"step "
                    f"{step:03d}/"
                    f"{max_steps:03d} "
                    f"loss="
                    f"{weighted_loss:.6f} "
                    f"grad_norm="
                    f"{row['grad_norm']:.6f}"
                )

            if step in (
                checkpoint_steps
            ):
                save_dir = (
                    save_checkpoint(
                        old=old,
                        step=step,
                        output_root=(
                            output_root
                        ),
                        policy=policy,
                        preprocessor=(
                            preprocessor
                        ),
                        postprocessor=(
                            postprocessor
                        ),
                    )
                )

                inference = (
                    old
                    .reload_and_inference_smoke(
                        save_dir=save_dir,
                        data=data,
                        device=device,
                        seed=(
                            20261190
                            + step
                        ),
                    )
                )

                checkpoints.append(
                    {
                        "step":
                            step,
                        "path":
                            str(
                                save_dir
                                .relative_to(
                                    ROOT
                                )
                            ),
                        "reload_shape":
                            list(
                                inference
                                .shape
                            ),
                        "reload_finite":
                            bool(
                                np.isfinite(
                                    inference
                                ).all()
                            ),
                    }
                )

                del inference
                torch.cuda.empty_cache()

                policy.train()

        log_path = (
            results_dir
            / "training_log.csv"
        )

        with log_path.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(
                    log_rows[
                        0
                    ].keys()
                ),
                lineterminator="\n",
            )

            writer.writeheader()
            writer.writerows(
                log_rows
            )

        metadata = {
            "experiment_id":
                protocol[
                    "experiment_id"
                ],
            "run":
                run_name,
            "target_key":
                args.target_key,
            "teacher_used":
                teacher_used,
            "source_git_commit":
                git_commit(),
            "protocol_path":
                str(
                    PROTOCOL_PATH
                    .relative_to(ROOT)
                ),
            "protocol_sha256":
                sha256_file(
                    PROTOCOL_PATH
                ),
            "old_trainer_path":
                str(
                    OLD_TRAINER_PATH
                    .relative_to(ROOT)
                ),
            "old_trainer_sha256":
                sha256_file(
                    OLD_TRAINER_PATH
                ),
            "training_data":
                str(
                    training_data
                    .relative_to(ROOT)
                ),
            "training_data_sha256":
                sha256_file(
                    training_data
                ),
            "base_checkpoint":
                str(
                    base_checkpoint
                    .relative_to(ROOT)
                ),
            "sample_count":
                expected_n,
            "effective_batch_size":
                effective_batch,
            "micro_batch_size":
                micro_batch,
            "gradient_accumulation_steps":
                accumulation,
            "optimizer":
                "AdamW",
            "learning_rate":
                float(
                    optimization[
                        "learning_rate"
                    ]
                ),
            "scheduler":
                "constant",
            "training_seed":
                training_seed,
            "step_seed_rule":
                "training_seed + zero_based_step",
            "checkpoint_steps":
                checkpoint_steps,
            "total_parameters":
                total_params,
            "trainable_parameters":
                trainable_params,
            "first_loss":
                log_rows[0][
                    "loss"
                ],
            "final_loss":
                log_rows[-1][
                    "loss"
                ],
            "checkpoints":
                checkpoints,
            "checkpoint_selection_performed":
                False,
            "pointwise_used":
                pointwise_used,
            "response_used":
                response_used,
            "target_definition":
                target_definition,
        }

        metadata_path = (
            results_dir
            / "training_metadata.json"
        )

        metadata_path.write_text(
            json.dumps(
                metadata,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        checkpoint_hash_path = (
            results_dir
            / "checkpoint_files.sha256"
        )

        checkpoint_files = []

        for item in checkpoints:
            cp = (
                ROOT
                / item[
                    "path"
                ]
            )

            for name in [
                "config.json",
                "model.safetensors",
                "policy_preprocessor.json",
                "policy_postprocessor.json",
            ]:
                path = (
                    cp
                    / name
                )

                if not path.is_file():
                    raise RuntimeError(
                        f"Checkpoint missing "
                        f"{path}"
                    )

                checkpoint_files.append(
                    path
                )

        with checkpoint_hash_path.open(
            "w",
            encoding="utf-8",
        ) as f:
            for path in (
                checkpoint_files
            ):
                f.write(
                    f"{sha256_file(path)}  "
                    f"{path.relative_to(ROOT)}"
                    f"\n"
                )

        print()
        print(
            "training log:",
            log_path,
        )

        print(
            "metadata:",
            metadata_path,
        )

        print(
            "checkpoint hash manifest:",
            checkpoint_hash_path,
        )

        print()
        print(
            "MATCHED-CONTROL "
            "TRAINING COMPLETE"
        )


if __name__ == "__main__":
    main()
