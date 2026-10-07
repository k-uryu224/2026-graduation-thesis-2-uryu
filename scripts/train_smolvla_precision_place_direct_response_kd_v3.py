#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = (
    ROOT
    / "configs/training/"
    "precision_place_direct_response_kd_v3_protocol.json"
)

WRAPPER = (
    ROOT
    / "scripts/"
    "train_smolvla_precision_place_kd_v1.py"
)


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--condition",
        required=True,
        choices=[
            "matched_control",
            "direct_response_lambda025",
            "direct_response_lambda050",
            "direct_response_lambda100",
        ],
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
    )

    return parser.parse_args()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def git_commit() -> str:
    return subprocess.check_output(
        [
            "git",
            "rev-parse",
            "HEAD",
        ],
        cwd=ROOT,
        text=True,
    ).strip()


def load_wrapper_and_helper():
    spec = importlib.util.spec_from_file_location(
        "precision_place_v3_wrapper",
        WRAPPER,
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not load precision-place wrapper."
        )

    wrapper = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = wrapper

    spec.loader.exec_module(
        wrapper
    )

    helper = (
        wrapper.load_old_trainer()
    )

    required = [
        "build_training_batch",
        "set_all_seeds",
        "count_parameters",
        "save_checkpoint_bundle",
    ]

    for name in required:
        if not hasattr(
            helper,
            name,
        ):
            raise RuntimeError(
                f"Helper missing: {name}"
            )

    return helper


def slice_batch(
    batch,
    start,
    end,
    full_n,
):
    out = {}

    for key, value in batch.items():
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and int(
                value.shape[0]
            ) == full_n
        ):
            out[key] = value[
                start:end
            ]

        elif (
            isinstance(value, list)
            and len(value) == full_n
        ):
            out[key] = value[
                start:end
            ]

        else:
            out[key] = value

    return out


def gather_pair(
    batch,
    indices,
    full_n,
    device,
):
    index = torch.tensor(
        indices,
        dtype=torch.long,
        device=device,
    )

    out = {}

    for key, value in batch.items():
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and int(
                value.shape[0]
            ) == full_n
        ):
            out[key] = (
                value.index_select(
                    0,
                    index,
                )
            )
        else:
            out[key] = value

    return out


def find_pairs(data):
    xs = np.asarray(
        data["object_x_m"],
        dtype=np.float64,
    )

    vids = np.asarray(
        data["variation_ids"]
    ).astype(str)

    if len(xs) != 60:
        raise RuntimeError(
            f"Expected 60 samples, got {len(xs)}"
        )

    for x in [
        0.220,
        0.240,
        0.260,
    ]:
        count = int(
            np.count_nonzero(
                np.isclose(
                    xs,
                    x,
                    atol=1e-6,
                    rtol=0.0,
                )
            )
        )

        if count != 20:
            raise RuntimeError(
                f"x={x:.3f}: expected 20, got {count}"
            )

    for x in [
        0.230,
        0.250,
    ]:
        if np.any(
            np.isclose(
                xs,
                x,
                atol=1e-6,
                rtol=0.0,
            )
        ):
            raise RuntimeError(
                f"Forbidden x={x:.3f} present."
            )

    expected_vids = {
        f"v{i:02d}"
        for i in range(20)
    }

    if set(
        vids.tolist()
    ) != expected_vids:
        raise RuntimeError(
            "Unexpected variation IDs."
        )

    def find_index(
        x,
        variation,
    ):
        match = np.where(
            np.isclose(
                xs,
                x,
                atol=1e-6,
                rtol=0.0,
            )
            & (
                vids == variation
            )
        )[0]

        if len(match) != 1:
            raise RuntimeError(
                (
                    x,
                    variation,
                    match.tolist(),
                )
            )

        return int(
            match[0]
        )

    return [
        (
            f"v{i:02d}",
            find_index(
                0.240,
                f"v{i:02d}",
            ),
            find_index(
                0.260,
                f"v{i:02d}",
            ),
        )
        for i in range(20)
    ]


def save_checkpoint(
    *,
    helper,
    output_root,
    policy,
    preprocessor,
    postprocessor,
):
    save_dir = (
        output_root
        / "checkpoints"
        / "000010"
        / "pretrained_model"
    )

    save_dir.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    helper.save_checkpoint_bundle(
        save_dir=save_dir,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
    )

    return save_dir


def main():
    args = parse_args()

    protocol = json.loads(
        PROTOCOL.read_text(
            encoding="utf-8"
        )
    )

    condition_cfg = (
        protocol[
            "conditions"
        ][
            args.condition
        ]
    )

    lambda_value = float(
        condition_cfg[
            "lambda"
        ]
    )

    optimization = (
        protocol[
            "optimization"
        ]
    )

    base_checkpoint = (
        ROOT
        / protocol[
            "base_checkpoint"
        ]
    )

    training_data = (
        ROOT
        / protocol[
            "training_data"
        ]
    )

    output_root = (
        args.output_root
        if args.output_root.is_absolute()
        else ROOT / args.output_root
    )

    results_dir = (
        args.results_dir
        if args.results_dir.is_absolute()
        else ROOT / args.results_dir
    )

    if not base_checkpoint.is_dir():
        raise RuntimeError(
            f"Missing base checkpoint: {base_checkpoint}"
        )

    if not training_data.is_file():
        raise RuntimeError(
            f"Missing training data: {training_data}"
        )

    helper = (
        load_wrapper_and_helper()
    )

    device = torch.device(
        "cuda"
    )

    training_seed = int(
        optimization[
            "training_seed"
        ]
    )

    helper.set_all_seeds(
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

    (
        preprocessor,
        postprocessor,
    ) = (
        helper.make_pre_post_processors(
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
    )

    with np.load(
        training_data,
        allow_pickle=False,
    ) as data:

        required = {
            "object_x_m",
            "variation_ids",
            "target_matched_control",
            "target_cross_response_alpha100",
        }

        missing = (
            required
            - set(
                data.files
            )
        )

        if missing:
            raise RuntimeError(
                f"Missing keys: {sorted(missing)}"
            )

        pairs = find_pairs(
            data
        )

        matched = (
            helper.build_training_batch(
                data=data,
                target_key=(
                    "target_matched_control"
                ),
                preprocessor=preprocessor,
                device=device,
            )
        )

        full_n = int(
            matched[
                "action"
            ].shape[0]
        )

        if full_n != 60:
            raise RuntimeError(
                f"Expected 60 processed samples, got {full_n}"
            )

        action_dim = int(
            policy.config
            .action_feature
            .shape[0]
        )

        if action_dim != 6:
            raise RuntimeError(
                f"Expected action_dim=6, got {action_dim}"
            )

        teacher_action = None

        if lambda_value > 0.0:
            teacher_batch = (
                helper.build_training_batch(
                    data=data,
                    target_key=(
                        "target_cross_response_alpha100"
                    ),
                    preprocessor=preprocessor,
                    device=device,
                )
            )

            teacher_action = (
                teacher_batch[
                    "action"
                ]
                .detach()
                .clone()
            )

            del teacher_batch

        total_params, trainable_params = (
            helper.count_parameters(
                policy
            )
        )

        print(
            "condition:",
            args.condition,
        )

        print(
            "lambda:",
            lambda_value,
        )

        print(
            "processed action:",
            tuple(
                matched[
                    "action"
                ].shape
            ),
        )

        print(
            "response pairs:",
            len(pairs),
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
            print()
            print(
                "DIRECT RESPONSE KD V3 "
                "TRAINER VALIDATION PASSED"
            )
            return

        if output_root.exists():
            raise RuntimeError(
                f"Output already exists: {output_root}"
            )

        if results_dir.exists():
            raise RuntimeError(
                f"Results already exist: {results_dir}"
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
            parameter
            for parameter
            in policy.parameters()
            if parameter.requires_grad
        ]

        optimizer = torch.optim.AdamW(
            parameters,
            lr=float(
                optimization[
                    "learning_rate"
                ]
            ),
            betas=tuple(
                float(value)
                for value
                in optimization[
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

        max_steps = int(
            optimization[
                "steps"
            ]
        )

        if max_steps != 10:
            raise RuntimeError(
                f"Expected 10 steps, got {max_steps}"
            )

        effective_batch = int(
            optimization[
                "effective_batch_size"
            ]
        )

        micro_batch = int(
            optimization[
                "micro_batch_size"
            ]
        )

        accumulation = int(
            optimization[
                "gradient_accumulation_steps"
            ]
        )

        if (
            effective_batch != 60
            or micro_batch != 5
            or accumulation != 12
        ):
            raise RuntimeError(
                "Unexpected batch construction."
            )

        response_seed_base = int(
            optimization[
                "response_noise_seed_base"
            ]
        )

        grad_clip_norm = float(
            optimization[
                "grad_clip_norm"
            ]
        )

        log_rows = []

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

            helper.set_all_seeds(
                step_seed
            )

            optimizer.zero_grad(
                set_to_none=True
            )

            # Exact matched-control demo schedule.
            full_noise = (
                policy.model
                .sample_noise(
                    (
                        effective_batch,
                        int(
                            policy.config.chunk_size
                        ),
                        int(
                            policy.config.max_action_dim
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

            demo_loss_value = 0.0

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

                micro = slice_batch(
                    matched,
                    start,
                    end,
                    effective_batch,
                )

                demo_loss, _ = (
                    policy.forward(
                        micro,
                        noise=full_noise[
                            start:end
                        ],
                        time=full_time[
                            start:end
                        ],
                    )
                )

                if not torch.isfinite(
                    demo_loss
                ):
                    raise RuntimeError(
                        (
                            "Non-finite demo loss "
                            f"at step {step}, "
                            f"micro {micro_index}"
                        )
                    )

                weight = (
                    micro_batch
                    / effective_batch
                )

                (
                    demo_loss
                    * weight
                ).backward()

                demo_loss_value += (
                    float(
                        demo_loss
                        .detach()
                        .cpu()
                    )
                    * weight
                )

            response_loss_value = 0.0

            # Critical equivalence rule:
            # lambda=0 executes NO response forward.
            if lambda_value > 0.0:
                assert teacher_action is not None

                for pair_index, (
                    variation,
                    i240,
                    i260,
                ) in enumerate(
                    pairs
                ):
                    teacher_response = (
                        teacher_action[
                            i260,
                            :,
                            :action_dim,
                        ]
                        -
                        matched["action"][
                            i240,
                            :,
                            :action_dim,
                        ]
                    ).detach()

                    pair = gather_pair(
                        matched,
                        [
                            i240,
                            i260,
                        ],
                        effective_batch,
                        device,
                    )

                    images, img_masks = (
                        policy.prepare_images(
                            pair
                        )
                    )

                    state = (
                        policy.prepare_state(
                            pair
                        )
                    )

                    lang_tokens = pair[
                        "observation.language.tokens"
                    ]

                    lang_masks = pair[
                        "observation.language.attention_mask"
                    ]

                    response_seed = (
                        response_seed_base
                        + 1000
                        * zero_step
                        + pair_index
                    )

                    generator = (
                        torch.Generator(
                            device=device
                        )
                    )

                    generator.manual_seed(
                        response_seed
                    )

                    one_noise = torch.randn(
                        (
                            1,
                            int(
                                policy.config.chunk_size
                            ),
                            int(
                                policy.config.max_action_dim
                            ),
                        ),
                        generator=generator,
                        device=device,
                        dtype=torch.float32,
                    )

                    paired_noise = (
                        one_noise.repeat(
                            2,
                            1,
                            1,
                        )
                    )

                    sampled = (
                        policy.model
                        .sample_actions(
                            images,
                            img_masks,
                            lang_tokens,
                            lang_masks,
                            state,
                            noise=paired_noise,
                        )
                    )

                    sampled = sampled[
                        :,
                        :,
                        :action_dim,
                    ]

                    if not sampled.requires_grad:
                        raise RuntimeError(
                            "Response action lost gradient."
                        )

                    student_response = (
                        sampled[1]
                        - sampled[0]
                    )

                    pair_loss = (
                        F.mse_loss(
                            student_response,
                            teacher_response,
                        )
                    )

                    if not torch.isfinite(
                        pair_loss
                    ):
                        raise RuntimeError(
                            (
                                "Non-finite response loss "
                                f"at step {step}, "
                                f"{variation}"
                            )
                        )

                    (
                        lambda_value
                        * pair_loss
                        / len(pairs)
                    ).backward()

                    response_loss_value += (
                        float(
                            pair_loss
                            .detach()
                            .cpu()
                        )
                        / len(pairs)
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

            total_objective = (
                demo_loss_value
                + lambda_value
                * response_loss_value
            )

            row = {
                "step":
                    step,

                "step_seed":
                    step_seed,

                "demo_loss":
                    demo_loss_value,

                "response_loss":
                    response_loss_value,

                "lambda":
                    lambda_value,

                "total_objective":
                    total_objective,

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

            print(
                f"step {step:03d}/010 "
                f"demo={demo_loss_value:.6f} "
                f"response={response_loss_value:.6f} "
                f"lambda={lambda_value:.6f} "
                f"total={total_objective:.6f} "
                f"grad_norm={row['grad_norm']:.6f}"
            )

        checkpoint = save_checkpoint(
            helper=helper,
            output_root=output_root,
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
        )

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
                fieldnames=[
                    "step",
                    "step_seed",
                    "demo_loss",
                    "response_loss",
                    "lambda",
                    "total_objective",
                    "grad_norm",
                    "learning_rate",
                ],
            )

            writer.writeheader()
            writer.writerows(
                log_rows
            )

        metadata = {
            "experiment_id":
                "precision_place_direct_response_kd_v3",

            "condition":
                args.condition,

            "lambda":
                lambda_value,

            "lambda_multiplier":
                float(
                    condition_cfg[
                        "lambda_multiplier"
                    ]
                ),

            "teacher_response_used":
                bool(
                    condition_cfg[
                        "teacher_response_used"
                    ]
                ),

            "base_checkpoint":
                str(
                    base_checkpoint
                    .relative_to(ROOT)
                ),

            "training_data":
                str(
                    training_data
                    .relative_to(ROOT)
                ),

            "protocol":
                str(
                    PROTOCOL
                    .relative_to(ROOT)
                ),

            "source_git_commit":
                git_commit(),

            "steps":
                max_steps,

            "training_seed":
                training_seed,

            "effective_batch_size":
                effective_batch,

            "micro_batch_size":
                micro_batch,

            "gradient_accumulation_steps":
                accumulation,

            "response_pair_count":
                len(pairs),

            "response_forward_executed":
                bool(
                    lambda_value > 0.0
                ),

            "first_demo_loss":
                log_rows[0][
                    "demo_loss"
                ],

            "final_demo_loss":
                log_rows[-1][
                    "demo_loss"
                ],

            "first_response_loss":
                log_rows[0][
                    "response_loss"
                ],

            "final_response_loss":
                log_rows[-1][
                    "response_loss"
                ],

            "checkpoint":
                str(
                    checkpoint
                    .relative_to(ROOT)
                ),

            "total_parameters":
                total_params,

            "trainable_parameters":
                trainable_params,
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

        files = [
            checkpoint
            / "config.json",

            checkpoint
            / "model.safetensors",

            checkpoint
            / "policy_preprocessor.json",

            checkpoint
            / "policy_postprocessor.json",
        ]

        for path in files:
            if not path.is_file():
                raise RuntimeError(
                    f"Checkpoint missing: {path}"
                )

        manifest_path = (
            results_dir
            / "checkpoint_files.sha256"
        )

        manifest_path.write_text(
            "".join(
                (
                    f"{sha256_file(path)}  "
                    f"{path.relative_to(ROOT)}\n"
                )
                for path in files
            ),
            encoding="utf-8",
        )

        print()
        print(
            "checkpoint:",
            checkpoint,
        )

        print(
            "training log:",
            log_path,
        )

        print(
            "metadata:",
            metadata_path,
        )

        print()
        print(
            "DIRECT RESPONSE KD V3 "
            "TRAINING COMPLETE"
        )


if __name__ == "__main__":
    main()
