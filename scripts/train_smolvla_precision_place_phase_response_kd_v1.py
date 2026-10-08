#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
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
      "precision_place_phase_response_kd_v1_protocol.json"
)

OLD_V3 = (
    ROOT
    / "scripts/"
      "train_smolvla_precision_place_direct_response_kd_v3.py"
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--condition",
        required=True,
        choices=[
            "matched_control",
            "phase_response_lambda025",
            "phase_response_lambda050",
            "phase_response_lambda100",
        ],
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


def load_old_v3():
    spec = (
        importlib.util
        .spec_from_file_location(
            "direct_response_v3_reuse",
            OLD_V3,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not load Direct Response v3 trainer."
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
        "load_wrapper_and_helper",
        "slice_batch",
        "gather_pair",
        "save_checkpoint",
        "sha256_file",
        "git_commit",
    ]

    for name in required:
        if not hasattr(
            module,
            name,
        ):
            raise RuntimeError(
                f"Old v3 trainer missing: {name}"
            )

    return module


def validate_phase_data(data):
    required = {
        "observation_state",
        "observation_images_top",
        "observation_images_wrist",
        "target_phase_teacher_mean_physical",
        "teacher_response_mean_physical",
        "object_x_m",
        "variation_ids",
        "pair_index",
        "pair_side",
        "source_phase",
    }

    missing = (
        required
        - set(data.files)
    )

    if missing:
        raise RuntimeError(
            f"Missing phase keys: {sorted(missing)}"
        )

    if data[
        "observation_state"
    ].shape != (40, 6):
        raise RuntimeError(
            "Expected 40 phase observations."
        )

    ids = (
        data["variation_ids"]
        .astype(str)
    )

    xs = (
        data["object_x_m"]
        .astype(np.float64)
    )

    phases = (
        data["source_phase"]
        .astype(str)
    )

    pair_index = data[
        "pair_index"
    ]

    pair_side = data[
        "pair_side"
    ]

    if not np.all(
        phases == "t3"
    ):
        raise RuntimeError(
            "Non-t3 observation present."
        )

    pairs = []

    for i in range(20):
        a = 2 * i
        b = a + 1

        variation = f"p{i:02d}"

        if (
            ids[a] != variation
            or ids[b] != variation
        ):
            raise RuntimeError(
                f"Variation pair mismatch: {i}"
            )

        if (
            int(pair_index[a]) != i
            or int(pair_index[b]) != i
        ):
            raise RuntimeError(
                f"Pair index mismatch: {i}"
            )

        if (
            int(pair_side[a]) != 0
            or int(pair_side[b]) != 1
        ):
            raise RuntimeError(
                f"Pair side mismatch: {i}"
            )

        if not np.isclose(
            xs[a],
            0.240,
            atol=1e-6,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"Bad x=.240 pair: {i}"
            )

        if not np.isclose(
            xs[b],
            0.260,
            atol=1e-6,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"Bad x=.260 pair: {i}"
            )

        if not np.array_equal(
            data["observation_state"][a],
            data["observation_state"][b],
        ):
            raise RuntimeError(
                f"State mismatch within pair: {i}"
            )

        pairs.append(
            (
                variation,
                a,
                b,
            )
        )

    return pairs


def main():
    args = parse_args()

    protocol = json.loads(
        PROTOCOL.read_text(
            encoding="utf-8"
        )
    )

    condition_cfg = (
        protocol["conditions"][
            args.condition
        ]
    )

    lambda_value = float(
        condition_cfg["lambda"]
    )

    optimization = (
        protocol["optimization"]
    )

    base_checkpoint = (
        ROOT
        / protocol["base_checkpoint"]
    )

    demo_data_path = (
        ROOT
        / protocol["demo_data"]
    )

    phase_data_path = (
        ROOT
        / protocol["phase_response_data"]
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

    for path in [
        base_checkpoint,
        demo_data_path,
        phase_data_path,
    ]:
        if not path.exists():
            raise RuntimeError(
                f"Missing: {path}"
            )

    old = load_old_v3()

    helper = (
        old.load_wrapper_and_helper()
    )

    device = torch.device(
        "cuda"
    )

    training_seed = int(
        optimization[
            "training_seed"
        ]
    )

    if training_seed != 20261110:
        raise RuntimeError(
            "Training seed changed."
        )

    response_seed_base = int(
        optimization[
            "response_noise_seed_base"
        ]
    )

    if response_seed_base != 20270330:
        raise RuntimeError(
            "Response seed base changed."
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

    with (
        np.load(
            demo_data_path,
            allow_pickle=False,
        ) as demo_data,
        np.load(
            phase_data_path,
            allow_pickle=False,
        ) as phase_data,
    ):
        if (
            "target_matched_control"
            not in demo_data.files
        ):
            raise RuntimeError(
                "Demo target missing."
            )

        pairs = validate_phase_data(
            phase_data
        )

        matched = (
            helper.build_training_batch(
                data=demo_data,
                target_key=(
                    "target_matched_control"
                ),
                preprocessor=preprocessor,
                device=device,
            )
        )

        if matched[
            "action"
        ].shape != (60, 50, 6):
            raise RuntimeError(
                "Unexpected demo batch shape."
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

        phase_batch = None
        teacher_action = None

        # Critical matched-control equivalence:
        # lambda=0 performs no phase-response preprocessing
        # and no phase-response model forward.
        if lambda_value > 0.0:
            phase_batch = (
                helper.build_training_batch(
                    data=phase_data,
                    target_key=(
                        "target_phase_teacher_mean_physical"
                    ),
                    preprocessor=preprocessor,
                    device=device,
                )
            )

            if phase_batch[
                "action"
            ].shape != (40, 50, 6):
                raise RuntimeError(
                    "Unexpected phase batch shape."
                )

            teacher_action = (
                phase_batch[
                    "action"
                ]
                .detach()
                .clone()
            )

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
            "demo processed action:",
            tuple(
                matched["action"].shape
            ),
        )

        print(
            "phase response pairs:",
            len(pairs),
        )

        print(
            "phase response forward:",
            bool(
                lambda_value > 0.0
            ),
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
                "PHASE RESPONSE KD V1 "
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
            p
            for p in policy.parameters()
            if p.requires_grad
        ]

        optimizer = torch.optim.AdamW(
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
                optimization["eps"]
            ),
            weight_decay=float(
                optimization[
                    "weight_decay"
                ]
            ),
        )

        max_steps = int(
            optimization["steps"]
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
            max_steps != 10
            or effective_batch != 60
            or micro_batch != 5
            or accumulation != 12
        ):
            raise RuntimeError(
                "Unexpected optimization schedule."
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
                zero_step + 1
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

            # Exact old matched-control demo schedule.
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

                micro = old.slice_batch(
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
                        f"Non-finite demo loss at step {step}"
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

            if lambda_value > 0.0:
                assert phase_batch is not None
                assert teacher_action is not None

                for pair_idx, (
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
                        teacher_action[
                            i240,
                            :,
                            :action_dim,
                        ]
                    ).detach()

                    pair = old.gather_pair(
                        phase_batch,
                        [
                            i240,
                            i260,
                        ],
                        40,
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
                        + pair_idx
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
                            "Non-finite response loss "
                            f"at step {step}, {variation}"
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
                    ),
                "learning_rate":
                    float(
                        optimizer
                        .param_groups[0]["lr"]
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

        checkpoint = old.save_checkpoint(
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
                protocol[
                    "experiment_id"
                ],
            "condition":
                args.condition,
            "phase":
                "t3",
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
            "demo_data":
                str(
                    demo_data_path
                    .relative_to(ROOT)
                ),
            "phase_response_data":
                str(
                    phase_data_path
                    .relative_to(ROOT)
                ),
            "protocol":
                str(
                    PROTOCOL.relative_to(
                        ROOT
                    )
                ),
            "source_git_commit":
                old.git_commit(),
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
            "response_seed_base":
                response_seed_base,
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
                    f"{old.sha256_file(path)}  "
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
            "PHASE RESPONSE KD V1 "
            "TRAINING COMPLETE"
        )


if __name__ == "__main__":
    main()
