#!/usr/bin/env python3

import argparse
import csv
import hashlib
import importlib.util
import json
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
    "x_local_kd_selective_retention_v2_finetune_protocol.json"
)

V1_TRAINER_PATH = (
    ROOT
    / "scripts/"
    "train_smolvla_x_local_kd_selective_v1.py"
)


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


def load_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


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


def load_v1_trainer():
    spec = (
        importlib.util
        .spec_from_file_location(
            "selective_v1_trainer",
            V1_TRAINER_PATH,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not import selective v1 trainer."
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

    required = [
        "load_old_trainer",
        "validate_training_data",
        "slice_batch",
        "save_checkpoint",
    ]

    for name in required:
        if not hasattr(
            module,
            name,
        ):
            raise RuntimeError(
                f"Selective v1 trainer missing {name}"
            )

    return module


def forward_with_velocity(
    policy,
    batch,
    *,
    noise,
    time,
    no_grad,
):
    captured = []

    def hook(
        _module,
        _inputs,
        output,
    ):
        captured.append(
            output
        )

    handle = (
        policy.model
        .action_out_proj
        .register_forward_hook(
            hook
        )
    )

    try:
        if no_grad:
            with torch.no_grad():
                loss, loss_dict = (
                    policy.forward(
                        batch,
                        noise=noise,
                        time=time,
                    )
                )
        else:
            loss, loss_dict = (
                policy.forward(
                    batch,
                    noise=noise,
                    time=time,
                )
            )
    finally:
        handle.remove()

    if len(captured) != 1:
        raise RuntimeError(
            "Expected exactly one velocity "
            f"capture, got {len(captured)}"
        )

    velocity = captured[0]

    if velocity.ndim != 3:
        raise RuntimeError(
            "Unexpected velocity shape: "
            f"{tuple(velocity.shape)}"
        )

    return (
        loss,
        loss_dict,
        velocity,
    )


def build_position_mask(
    xs,
    positions,
):
    mask = np.zeros(
        xs.shape[0],
        dtype=bool,
    )

    for x in positions:
        mask |= np.isclose(
            xs,
            float(x),
            atol=1e-6,
        )

    return mask


def count_retention_elements(
    batch,
    retention_mask,
    action_dim,
):
    if retention_mask.dtype != torch.bool:
        raise RuntimeError(
            "Retention mask must be boolean."
        )

    n_retained = int(
        retention_mask.sum().item()
    )

    if n_retained <= 0:
        raise RuntimeError(
            "Retention mask is empty."
        )

    if "action_is_pad" not in batch:
        return (
            n_retained
            * int(
                batch[
                    "action"
                ].shape[1]
            )
            * action_dim
        )

    pad = (
        batch[
            "action_is_pad"
        ][retention_mask]
        .bool()
    )

    valid_steps = int(
        (~pad).sum().item()
    )

    return (
        valid_steps
        * action_dim
    )


def retention_sum_and_count(
    current_velocity,
    reference_velocity,
    micro,
    local_retention_mask,
    action_dim,
):
    if not bool(
        local_retention_mask.any()
    ):
        return (
            current_velocity.sum()
            * 0.0,
            0,
        )

    current = (
        current_velocity[
            local_retention_mask,
            :,
            :action_dim,
        ]
    )

    reference = (
        reference_velocity[
            local_retention_mask
            .detach()
            .cpu(),
            :,
            :action_dim,
        ]
        .to(
            device=current.device,
            dtype=current.dtype,
        )
    )

    squared = (
        current
        - reference
    ).pow(2)

    if "action_is_pad" not in micro:
        return (
            squared.sum(),
            int(
                squared.numel()
            ),
        )

    pad = (
        micro[
            "action_is_pad"
        ][local_retention_mask]
        .bool()
    )

    valid = (
        (~pad)
        .unsqueeze(-1)
        .expand_as(
            squared
        )
    )

    return (
        squared
        .masked_select(
            valid
        )
        .sum(),
        int(
            valid.sum()
            .item()
        ),
    )


def precompute_frozen_reference(
    *,
    policy,
    batch,
    old,
    slice_batch,
    training_seed,
    max_steps,
    effective_batch,
    micro_batch,
    accumulation,
    device,
    action_dim,
):
    print()
    print(
        "precomputing frozen-base "
        "retention reference..."
    )

    policy.eval()

    cache = []

    for zero_step in range(
        max_steps
    ):
        step_seed = (
            training_seed
            + zero_step
        )

        old.set_all_seeds(
            step_seed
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

        velocity_cpu = (
            torch.empty(
                (
                    effective_batch,
                    int(
                        policy.config
                        .chunk_size
                    ),
                    action_dim,
                ),
                dtype=torch.float32,
                device="cpu",
            )
        )

        for micro_index in range(
            accumulation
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

            _, _, velocity = (
                forward_with_velocity(
                    policy,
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
                    no_grad=True,
                )
            )

            velocity_cpu[
                start:end
            ].copy_(
                velocity[
                    :,
                    :,
                    :action_dim,
                ]
                .detach()
                .to(
                    device="cpu",
                    dtype=torch.float32,
                )
            )

        cache.append(
            {
                "noise":
                    full_noise
                    .detach()
                    .cpu(),
                "time":
                    full_time
                    .detach()
                    .cpu(),
                "velocity":
                    velocity_cpu,
            }
        )

    policy.train()

    print(
        "frozen reference:",
        len(cache),
        "steps cached",
    )

    return cache


def run_validate_smoke(
    *,
    policy,
    batch,
    old,
    slice_batch,
    retention_mask,
    training_seed,
    effective_batch,
    micro_batch,
    accumulation,
    device,
    action_dim,
):
    policy.eval()

    chosen = None

    for micro_index in range(
        accumulation
    ):
        start = (
            micro_index
            * micro_batch
        )

        end = (
            start
            + micro_batch
        )

        if bool(
            retention_mask[
                start:end
            ].any()
        ):
            chosen = (
                start,
                end,
            )
            break

    if chosen is None:
        raise RuntimeError(
            "No retention micro-batch found."
        )

    start, end = chosen

    old.set_all_seeds(
        training_seed
    )

    noise_a = (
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

    time_a = (
        policy.model
        .sample_time(
            effective_batch,
            device,
        )
    )

    micro = (
        slice_batch(
            batch,
            start,
            end,
            effective_batch,
        )
    )

    _, _, velocity_a = (
        forward_with_velocity(
            policy,
            micro,
            noise=noise_a[
                start:end
            ],
            time=time_a[
                start:end
            ],
            no_grad=True,
        )
    )

    old.set_all_seeds(
        training_seed
    )

    noise_b = (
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

    time_b = (
        policy.model
        .sample_time(
            effective_batch,
            device,
        )
    )

    if not torch.equal(
        noise_a,
        noise_b,
    ):
        raise RuntimeError(
            "Flow-noise regeneration mismatch."
        )

    if not torch.equal(
        time_a,
        time_b,
    ):
        raise RuntimeError(
            "Flow-time regeneration mismatch."
        )

    _, _, velocity_b = (
        forward_with_velocity(
            policy,
            micro,
            noise=noise_b[
                start:end
            ],
            time=time_b[
                start:end
            ],
            no_grad=True,
        )
    )

    max_abs = float(
        (
            velocity_a[
                :,
                :,
                :action_dim,
            ]
            - velocity_b[
                :,
                :,
                :action_dim,
            ]
        )
        .abs()
        .max()
        .cpu()
    )

    if max_abs > 1e-6:
        raise RuntimeError(
            "Frozen velocity repeat "
            f"mismatch: {max_abs}"
        )

    policy.train()

    print(
        "RETENTION FORWARD SMOKE PASSED "
        f"(repeat max_abs={max_abs:.3e})"
    )


def write_checkpoint_hashes(
    output_root,
    results_dir,
):
    path = (
        results_dir
        / "checkpoint_files.sha256"
    )

    files = sorted(
        p
        for p in output_root.rglob(
            "*"
        )
        if p.is_file()
    )

    with path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:
        for file_path in files:
            rel = (
                file_path
                .relative_to(ROOT)
            )

            f.write(
                f"{sha256_file(file_path)}  "
                f"{rel}\n"
            )

    return path


def main():
    args = parse_args()

    protocol = (
        load_json(
            PROTOCOL_PATH
        )
    )

    v1 = load_v1_trainer()
    old = v1.load_old_trainer()

    if (
        protocol[
            "stage"
        ]
        !=
        "pre_outcome_training_protocol"
    ):
        raise RuntimeError(
            "Unexpected protocol stage."
        )

    target_key = (
        protocol[
            "selective_target_key"
        ]
    )

    if args.target_key != target_key:
        raise RuntimeError(
            "Expected target key "
            f"{target_key}, got "
            f"{args.target_key}"
        )

    base_checkpoint = (
        ROOT
        / protocol[
            "base_checkpoint"
        ]
    )

    reference_checkpoint = (
        ROOT
        / protocol[
            "frozen_retention_reference_checkpoint"
        ]
    )

    if (
        base_checkpoint.resolve()
        !=
        reference_checkpoint.resolve()
    ):
        raise RuntimeError(
            "Retention reference must equal "
            "the frozen base checkpoint."
        )

    training_data = (
        args.training_data
        if args.training_data.is_absolute()
        else ROOT
        / args.training_data
    )

    expected_training_data = (
        ROOT
        / protocol[
            "training_data"
        ]
    )

    if (
        training_data.resolve()
        !=
        expected_training_data.resolve()
    ):
        raise RuntimeError(
            "Training data does not match "
            "the frozen protocol."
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
            "Missing base checkpoint: "
            f"{base_checkpoint}"
        )

    if not training_data.is_file():
        raise RuntimeError(
            "Missing training data: "
            f"{training_data}"
        )

    opt = protocol[
        "optimization"
    ]

    train_cfg = protocol[
        "training"
    ]

    objective = protocol[
        "objective"
    ]

    gate = protocol[
        "gate"
    ]

    if (
        str(
            opt[
                "optimizer"
            ]
        ).lower()
        != "adamw"
    ):
        raise RuntimeError(
            "Expected AdamW."
        )

    if (
        str(
            opt[
                "schedule"
            ]
        ).lower()
        != "constant"
    ):
        raise RuntimeError(
            "Expected constant schedule."
        )

    if bool(
        opt[
            "shuffle"
        ]
    ):
        raise RuntimeError(
            "Shuffle must remain false."
        )

    expected_n = int(
        protocol[
            "sample_count"
        ]
    )

    effective_batch = int(
        opt[
            "effective_batch_size"
        ]
    )

    micro_batch = int(
        opt[
            "micro_batch_size"
        ]
    )

    accumulation = int(
        opt[
            "gradient_accumulation_steps"
        ]
    )

    if expected_n != 25:
        raise RuntimeError(
            "Expected sample_count=25."
        )

    if effective_batch != expected_n:
        raise RuntimeError(
            "Effective batch must equal "
            "all 25 samples."
        )

    if (
        micro_batch
        * accumulation
        != effective_batch
    ):
        raise RuntimeError(
            "Micro-batch accumulation mismatch."
        )

    checkpoint_steps = [
        int(x)
        for x in train_cfg[
            "candidate_checkpoint_steps"
        ]
    ]

    if checkpoint_steps != [
        5,
        10,
        15,
    ]:
        raise RuntimeError(
            "Unexpected checkpoint steps."
        )

    max_steps = int(
        train_cfg[
            "formal_checkpoint_step"
        ]
    )

    if max_steps != 15:
        raise RuntimeError(
            "Formal checkpoint must be "
            "step 15."
        )

    if bool(
        train_cfg[
            "checkpoint_selection"
        ]
    ):
        raise RuntimeError(
            "Checkpoint selection must "
            "be disabled."
        )

    if bool(
        train_cfg[
            "evaluation_based_selection"
        ]
    ):
        raise RuntimeError(
            "Evaluation-based selection "
            "must be disabled."
        )

    training_seed = int(
        opt[
            "seed"
        ]
    )

    lambda_retention = float(
        objective[
            "lambda_retention"
        ]
    )

    if lambda_retention != 1.0:
        raise RuntimeError(
            "Frozen protocol requires "
            "lambda_retention=1.0."
        )

    if bool(
        objective[
            "lambda_sweep"
        ]
    ):
        raise RuntimeError(
            "Lambda sweep must remain disabled."
        )

    required_objective_flags = [
        "same_observation",
        "same_flow_time_t",
        "same_noise",
        "same_noised_action",
        "same_native_action_mask",
        "frozen_reference_stop_gradient",
        "frozen_reference_eval_mode",
    ]

    for key in required_objective_flags:
        if not bool(
            objective[
                key
            ]
        ):
            raise RuntimeError(
                f"Frozen objective flag "
                f"{key} must be true."
            )

    retention_positions = [
        float(x)
        for x in objective[
            "retention_positions_m"
        ]
    ]

    if retention_positions != [
        0.220,
        0.250,
        0.260,
    ]:
        raise RuntimeError(
            "Unexpected retention positions: "
            f"{retention_positions}"
        )

    teacher_positions = [
        float(x)
        for x in gate[
            "teacher_positions_m"
        ]
    ]

    if teacher_positions != [
        0.230,
        0.240,
    ]:
        raise RuntimeError(
            "Unexpected teacher positions: "
            f"{teacher_positions}"
        )

    expected_scope = {
        "freeze_vision_encoder":
            True,
        "train_expert_only":
            True,
        "train_state_proj":
            True,
    }

    with np.load(
        training_data,
        allow_pickle=False,
    ) as data:
        v1.validate_training_data(
            data,
            target_key,
            expected_n,
        )

        xs = (
            data[
                "object_x_m"
            ]
            .astype(
                np.float64
            )
        )

        retention_mask_np = (
            build_position_mask(
                xs,
                retention_positions,
            )
        )

        teacher_mask_np = (
            build_position_mask(
                xs,
                teacher_positions,
            )
        )

        if int(
            retention_mask_np.sum()
        ) != 15:
            raise RuntimeError(
                "Expected exactly "
                "15 retention samples."
            )

        if int(
            teacher_mask_np.sum()
        ) != 10:
            raise RuntimeError(
                "Expected exactly "
                "10 teacher-target samples."
            )

        if np.any(
            retention_mask_np
            & teacher_mask_np
        ):
            raise RuntimeError(
                "Teacher and retention "
                "masks overlap."
            )

        if not np.all(
            retention_mask_np
            | teacher_mask_np
        ):
            raise RuntimeError(
                "Gate does not cover "
                "all 25 samples."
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

        if (
            actual_scope
            != expected_scope
        ):
            raise RuntimeError(
                "Unexpected trainable "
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
                    "device":
                        "cuda",
                },
            },
        )

        batch = (
            old.build_training_batch(
                data=data,
                target_key=target_key,
                preprocessor=preprocessor,
                device=device,
            )
        )

        if int(
            batch[
                "action"
            ].shape[0]
        ) != expected_n:
            raise RuntimeError(
                "Processed batch size mismatch."
            )

        (
            total_params,
            trainable_params,
        ) = old.count_parameters(
            policy
        )

        expected_total = int(
            train_cfg[
                "expected_total_parameters"
            ]
        )

        expected_trainable = int(
            train_cfg[
                "expected_trainable_parameters"
            ]
        )

        if total_params != expected_total:
            raise RuntimeError(
                "Total parameters changed: "
                f"{total_params}"
            )

        if (
            trainable_params
            != expected_trainable
        ):
            raise RuntimeError(
                "Trainable parameters changed: "
                f"{trainable_params}"
            )

        action_dim = int(
            policy.config
            .action_feature
            .shape[0]
        )

        if action_dim != 6:
            raise RuntimeError(
                "Expected action_dim=6, "
                f"got {action_dim}"
            )

        retention_mask = (
            torch.as_tensor(
                retention_mask_np,
                dtype=torch.bool,
                device=device,
            )
        )

        retention_denominator = (
            count_retention_elements(
                batch,
                retention_mask,
                action_dim,
            )
        )

        if retention_denominator <= 0:
            raise RuntimeError(
                "Invalid retention denominator."
            )

        print(
            "processed batch:",
            expected_n,
        )
        print(
            "retention samples:",
            int(
                retention_mask_np.sum()
            ),
        )
        print(
            "teacher-target samples:",
            int(
                teacher_mask_np.sum()
            ),
        )
        print(
            "retention denominator:",
            retention_denominator,
        )
        print(
            "parameters total:",
            total_params,
        )
        print(
            "parameters trainable:",
            trainable_params,
        )

        if args.validate_only:
            run_validate_smoke(
                policy=policy,
                batch=batch,
                old=old,
                slice_batch=(
                    v1.slice_batch
                ),
                retention_mask=(
                    retention_mask
                ),
                training_seed=(
                    training_seed
                ),
                effective_batch=(
                    effective_batch
                ),
                micro_batch=(
                    micro_batch
                ),
                accumulation=(
                    accumulation
                ),
                device=device,
                action_dim=(
                    action_dim
                ),
            )

            print()
            print(
                "SELECTIVE KD + RETENTION V2 "
                "TRAINER VALIDATION PASSED"
            )
            return

        if output_root.exists():
            raise RuntimeError(
                "Output already exists: "
                f"{output_root}"
            )

        if results_dir.exists():
            raise RuntimeError(
                "Results already exist: "
                f"{results_dir}"
            )

        # Important: compute the frozen base reference
        # before any optimizer update. No second model is
        # required; the cache is fixed afterward.
        reference_cache = (
            precompute_frozen_reference(
                policy=policy,
                batch=batch,
                old=old,
                slice_batch=(
                    v1.slice_batch
                ),
                training_seed=(
                    training_seed
                ),
                max_steps=max_steps,
                effective_batch=(
                    effective_batch
                ),
                micro_batch=(
                    micro_batch
                ),
                accumulation=(
                    accumulation
                ),
                device=device,
                action_dim=(
                    action_dim
                ),
            )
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
                    opt[
                        "learning_rate"
                    ]
                ),
                betas=tuple(
                    float(x)
                    for x in opt[
                        "betas"
                    ]
                ),
                eps=float(
                    opt[
                        "eps"
                    ]
                ),
                weight_decay=float(
                    opt[
                        "weight_decay"
                    ]
                ),
            )
        )

        grad_clip_norm = float(
            opt[
                "gradient_clip_norm"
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

            reference = (
                reference_cache[
                    zero_step
                ]
            )

            if not torch.equal(
                full_noise
                .detach()
                .cpu(),
                reference[
                    "noise"
                ],
            ):
                raise RuntimeError(
                    "Noise schedule mismatch "
                    f"at step {step}"
                )

            if not torch.equal(
                full_time
                .detach()
                .cpu(),
                reference[
                    "time"
                ],
            ):
                raise RuntimeError(
                    "Time schedule mismatch "
                    f"at step {step}"
                )

            selective_loss_total = 0.0
            retention_loss_total = 0.0
            total_loss_value = 0.0

            observed_retention_elements = 0

            for micro_index in range(
                accumulation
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
                    v1.slice_batch(
                        batch,
                        start,
                        end,
                        effective_batch,
                    )
                )

                (
                    selective_loss,
                    _,
                    velocity,
                ) = forward_with_velocity(
                    policy,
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
                    no_grad=False,
                )

                if not torch.isfinite(
                    selective_loss
                ):
                    raise RuntimeError(
                        "Non-finite selective loss "
                        f"at step {step}, "
                        f"micro {micro_index}"
                    )

                local_retention_mask = (
                    retention_mask[
                        start:end
                    ]
                )

                reference_velocity = (
                    reference[
                        "velocity"
                    ][start:end]
                )

                (
                    retention_sum,
                    retention_count,
                ) = retention_sum_and_count(
                    velocity,
                    reference_velocity,
                    micro,
                    local_retention_mask,
                    action_dim,
                )

                if not torch.isfinite(
                    retention_sum
                ):
                    raise RuntimeError(
                        "Non-finite retention loss "
                        f"at step {step}, "
                        f"micro {micro_index}"
                    )

                observed_retention_elements += (
                    retention_count
                )

                weight = (
                    micro_batch
                    / effective_batch
                )

                selective_component = (
                    selective_loss
                    * weight
                )

                retention_component = (
                    retention_sum
                    / retention_denominator
                )

                total_component = (
                    selective_component
                    + lambda_retention
                    * retention_component
                )

                total_component.backward()

                selective_value = (
                    float(
                        selective_loss
                        .detach()
                        .cpu()
                    )
                    * weight
                )

                retention_value = (
                    float(
                        retention_sum
                        .detach()
                        .cpu()
                    )
                    / retention_denominator
                )

                selective_loss_total += (
                    selective_value
                )

                retention_loss_total += (
                    retention_value
                )

                total_loss_value += (
                    selective_value
                    + lambda_retention
                    * retention_value
                )

            if (
                observed_retention_elements
                != retention_denominator
            ):
                raise RuntimeError(
                    "Retention normalization "
                    "mismatch: "
                    f"{observed_retention_elements}"
                    " != "
                    f"{retention_denominator}"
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
                "selective_loss":
                    selective_loss_total,
                "retention_loss":
                    retention_loss_total,
                "lambda_retention":
                    lambda_retention,
                "total_loss":
                    total_loss_value,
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
                        .param_groups[
                            0
                        ][
                            "lr"
                        ]
                    ),
            }

            log_rows.append(
                row
            )

            if (
                step == 1
                or step == max_steps
            ):
                print(
                    f"step "
                    f"{step:03d}/"
                    f"{max_steps:03d} "
                    f"selective="
                    f"{selective_loss_total:.6f} "
                    f"retention="
                    f"{retention_loss_total:.6f} "
                    f"total="
                    f"{total_loss_value:.6f} "
                    f"grad_norm="
                    f"{row['grad_norm']:.6f}"
                )

            if step in checkpoint_steps:
                save_dir = (
                    v1.save_checkpoint(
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
                "selective_kd_retention_v2",
            "target_key":
                target_key,
            "teacher_target_precomputed":
                True,
            "source_git_commit":
                git_commit(),
            "protocol_path":
                str(
                    PROTOCOL_PATH
                    .relative_to(
                        ROOT
                    )
                ),
            "protocol_sha256":
                sha256_file(
                    PROTOCOL_PATH
                ),
            "implementation_path":
                str(
                    Path(
                        __file__
                    )
                    .resolve()
                    .relative_to(
                        ROOT
                    )
                ),
            "implementation_sha256":
                sha256_file(
                    Path(
                        __file__
                    ).resolve()
                ),
            "v1_trainer_path":
                str(
                    V1_TRAINER_PATH
                    .relative_to(
                        ROOT
                    )
                ),
            "v1_trainer_sha256":
                sha256_file(
                    V1_TRAINER_PATH
                ),
            "training_data":
                str(
                    training_data
                    .relative_to(
                        ROOT
                    )
                ),
            "training_data_sha256":
                sha256_file(
                    training_data
                ),
            "base_checkpoint":
                str(
                    base_checkpoint
                    .relative_to(
                        ROOT
                    )
                ),
            "frozen_retention_reference_checkpoint":
                str(
                    reference_checkpoint
                    .relative_to(
                        ROOT
                    )
                ),
            "sample_count":
                expected_n,
            "teacher_target_sample_count":
                int(
                    teacher_mask_np.sum()
                ),
            "retention_sample_count":
                int(
                    retention_mask_np.sum()
                ),
            "retention_positions_m":
                retention_positions,
            "lambda_retention":
                lambda_retention,
            "retention_reference_mode":
                (
                    "precomputed from base weights "
                    "in eval mode before optimizer "
                    "updates"
                ),
            "same_noise_and_time_verified_each_step":
                True,
            "retention_action_dim":
                action_dim,
            "retention_denominator":
                retention_denominator,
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
                    opt[
                        "learning_rate"
                    ]
                ),
            "scheduler":
                "constant",
            "training_seed":
                training_seed,
            "step_seed_rule":
                (
                    "training_seed + "
                    "zero_based_step"
                ),
            "candidate_checkpoint_steps":
                checkpoint_steps,
            "formal_checkpoint_step":
                max_steps,
            "total_parameters":
                total_params,
            "trainable_parameters":
                trainable_params,
            "first_selective_loss":
                log_rows[
                    0
                ][
                    "selective_loss"
                ],
            "final_selective_loss":
                log_rows[
                    -1
                ][
                    "selective_loss"
                ],
            "first_retention_loss":
                log_rows[
                    0
                ][
                    "retention_loss"
                ],
            "final_retention_loss":
                log_rows[
                    -1
                ][
                    "retention_loss"
                ],
            "first_total_loss":
                log_rows[
                    0
                ][
                    "total_loss"
                ],
            "final_total_loss":
                log_rows[
                    -1
                ][
                    "total_loss"
                ],
            "checkpoints":
                checkpoints,
            "checkpoint_selection_performed":
                False,
            "evaluation_based_selection":
                False,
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
            write_checkpoint_hashes(
                output_root,
                results_dir,
            )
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
            "checkpoint hashes:",
            checkpoint_hash_path,
        )
        print()
        print(
            "SELECTIVE KD + RETENTION V2 "
            "TRAINING COMPLETE"
        )


if __name__ == "__main__":
    main()
