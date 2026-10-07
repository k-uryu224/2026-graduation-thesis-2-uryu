#!/usr/bin/env python3

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


ROOT = Path(__file__).resolve().parents[1]

BASE = (
    ROOT
    / "outputs/train/"
    "smolvla_precision_place_v2_no_msaa/"
    "checkpoints/030000/pretrained_model"
)

DATA = (
    ROOT
    / "results/"
    "precision_place_cross_anchor_response_kd_v2/"
    "targets/"
    "training_samples_with_cross_anchor_response_kd.npz"
)

WRAPPER = (
    ROOT
    / "scripts/"
    "train_smolvla_precision_place_kd_v1.py"
)

OUTPUT = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "lambda_calibration/"
    "gradient_scale.json"
)

DEMO_SEED = 20261110
RESPONSE_SEED_BASE = 20270110


def load_wrapper_and_helper():
    spec = importlib.util.spec_from_file_location(
        "precision_place_wrapper_v3_calibration",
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

    helper = wrapper.load_old_trainer()

    required = [
        "build_training_batch",
        "set_all_seeds",
        "count_parameters",
    ]

    for name in required:
        if not hasattr(
            helper,
            name,
        ):
            raise RuntimeError(
                f"Helper missing: {name}"
            )

    return wrapper, helper


def grad_norm(policy):
    total = None
    count = 0

    for parameter in policy.parameters():
        if (
            parameter.requires_grad
            and parameter.grad is not None
        ):
            value = (
                parameter.grad
                .detach()
                .float()
                .pow(2)
                .sum()
            )

            total = (
                value
                if total is None
                else total + value
            )

            count += 1

    if total is None:
        return 0.0, 0

    return (
        float(
            torch.sqrt(total).cpu()
        ),
        count,
    )


def rms(x):
    return float(
        torch.sqrt(
            torch.mean(
                x.detach().float() ** 2
            )
        ).cpu()
    )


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
            and int(value.shape[0])
            == full_n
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
            and int(value.shape[0])
            == full_n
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


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    wrapper, helper = (
        load_wrapper_and_helper()
    )

    device = torch.device(
        "cuda"
    )

    with np.load(
        DATA,
        allow_pickle=False,
    ) as data:

        xs = np.asarray(
            data["object_x_m"],
            dtype=np.float64,
        )

        vids = np.asarray(
            data["variation_ids"]
        ).astype(str)

        if set(vids.tolist()) != {
            f"v{i:02d}"
            for i in range(20)
        }:
            raise RuntimeError(
                "Unexpected variation IDs."
            )

        for forbidden in [
            0.230,
            0.250,
        ]:
            if np.any(
                np.isclose(
                    xs,
                    forbidden,
                    atol=1e-6,
                    rtol=0.0,
                )
            ):
                raise RuntimeError(
                    f"Forbidden x={forbidden:.3f} present."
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

        pairs = [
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

        policy = (
            SmolVLAPolicy
            .from_pretrained(
                str(BASE)
            )
            .to(device)
        )

        (
            preprocessor,
            _postprocessor,
        ) = (
            helper.make_pre_post_processors(
                policy_cfg=policy.config,
                pretrained_path=str(BASE),
                preprocessor_overrides={
                    "device_processor": {
                        "device": "cuda",
                    },
                },
            )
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

        alpha100_batch = (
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
            alpha100_batch[
                "action"
            ]
            .detach()
            .clone()
        )

        del alpha100_batch

        action_dim = int(
            policy.config
            .action_feature
            .shape[0]
        )

        if action_dim != 6:
            raise RuntimeError(
                f"Expected 6 action dims, got {action_dim}"
            )

        full_n = int(
            matched[
                "action"
            ].shape[0]
        )

        if full_n != 60:
            raise RuntimeError(
                f"Expected 60 samples, got {full_n}"
            )

        total_params, trainable_params = (
            helper.count_parameters(
                policy
            )
        )

        policy.train()

        # ---------------------------------
        # Demo gradient: exact first-step
        # full-dataset schedule.
        # ---------------------------------

        policy.zero_grad(
            set_to_none=True
        )

        helper.set_all_seeds(
            DEMO_SEED
        )

        full_noise = (
            policy.model
            .sample_noise(
                (
                    60,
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
                60,
                device,
            )
        )

        demo_loss_value = 0.0

        micro_batch = 5

        for start in range(
            0,
            60,
            micro_batch,
        ):
            end = (
                start
                + micro_batch
            )

            micro = slice_batch(
                matched,
                start,
                end,
                60,
            )

            loss, _ = (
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
                loss
            ):
                raise RuntimeError(
                    "Non-finite demo loss."
                )

            weight = (
                micro_batch
                / 60.0
            )

            (
                loss
                * weight
            ).backward()

            demo_loss_value += (
                float(
                    loss
                    .detach()
                    .cpu()
                )
                * weight
            )

        (
            demo_grad_norm,
            demo_grad_tensors,
        ) = grad_norm(
            policy
        )

        if (
            not math.isfinite(
                demo_grad_norm
            )
            or demo_grad_norm <= 0.0
        ):
            raise RuntimeError(
                f"Invalid demo gradient norm: {demo_grad_norm}"
            )

        # ---------------------------------
        # Direct response gradient:
        # mean over 20 paired variations.
        # ---------------------------------

        policy.zero_grad(
            set_to_none=True
        )

        helper.set_all_seeds(
            RESPONSE_SEED_BASE
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

        per_pair = []

        for pair_index, (
            variation,
            i240,
            i260,
        ) in enumerate(pairs):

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
                60,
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

            seed = (
                RESPONSE_SEED_BASE
                + pair_index
            )

            generator = torch.Generator(
                device=device
            )

            generator.manual_seed(
                seed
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
                    "Sampled action lost gradient."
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
                        f"for {variation}."
                    )
                )

            (
                pair_loss
                / 20.0
            ).backward()

            per_pair.append({
                "variation_id":
                    variation,
                "reference_index":
                    i240,
                "target_index":
                    i260,
                "noise_seed":
                    seed,
                "loss":
                    float(
                        pair_loss
                        .detach()
                        .cpu()
                    ),
                "teacher_response_rms":
                    rms(
                        teacher_response
                    ),
                "student_response_rms":
                    rms(
                        student_response
                    ),
                "response_error_rms":
                    rms(
                        student_response
                        - teacher_response
                    ),
            })

        (
            response_grad_norm,
            response_grad_tensors,
        ) = grad_norm(
            policy
        )

        if (
            not math.isfinite(
                response_grad_norm
            )
            or response_grad_norm
            <= 0.0
        ):
            raise RuntimeError(
                (
                    "Invalid response gradient "
                    f"norm: {response_grad_norm}"
                )
            )

        lambda_ref = (
            demo_grad_norm
            / response_grad_norm
        )

        candidates = {
            "lambda_025":
                0.25 * lambda_ref,
            "lambda_050":
                0.50 * lambda_ref,
            "lambda_100":
                1.00 * lambda_ref,
        }

        response_loss_mean = float(
            np.mean([
                row["loss"]
                for row in per_pair
            ])
        )

        peak_gib = (
            torch.cuda
            .max_memory_allocated(
                device
            )
            / (1024 ** 3)
        )

        result = {
            "experiment_id":
                "precision_place_direct_response_kd_v3",

            "calibration":
                "base_checkpoint_gradient_scale",

            "base_checkpoint":
                str(
                    BASE.relative_to(ROOT)
                ),

            "demo_seed":
                DEMO_SEED,

            "response_seed_base":
                RESPONSE_SEED_BASE,

            "pair_count":
                20,

            "demo_loss":
                demo_loss_value,

            "demo_gradient_norm":
                demo_grad_norm,

            "demo_gradient_tensor_count":
                demo_grad_tensors,

            "response_loss_mean":
                response_loss_mean,

            "response_gradient_norm":
                response_grad_norm,

            "response_gradient_tensor_count":
                response_grad_tensors,

            "lambda_ref":
                lambda_ref,

            "lambda_candidates":
                candidates,

            "total_parameters":
                total_params,

            "trainable_parameters":
                trainable_params,

            "peak_cuda_memory_gib":
                float(
                    peak_gib
                ),

            "optimizer_step_performed":
                False,

            "weights_modified":
                False,

            "rollout_results_used":
                False,

            "per_pair":
                per_pair,
        }

        OUTPUT.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        OUTPUT.write_text(
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        print(
            "=== DIRECT RESPONSE KD V3 "
            "LAMBDA CALIBRATION ==="
        )

        print(
            "demo loss:",
            demo_loss_value,
        )

        print(
            "demo gradient norm:",
            demo_grad_norm,
        )

        print(
            "response loss mean:",
            response_loss_mean,
        )

        print(
            "response gradient norm:",
            response_grad_norm,
        )

        print(
            "lambda_ref:",
            lambda_ref,
        )

        print(
            "lambda candidates:",
            candidates,
        )

        print(
            "peak CUDA GiB:",
            peak_gib,
        )

        print(
            "optimizer step performed: False"
        )

        print()
        print(
            "V3 LAMBDA CALIBRATION: PASS"
        )


if __name__ == "__main__":
    main()
