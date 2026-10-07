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

OLD_TRAINER = (
    ROOT
    / "scripts/"
    "train_smolvla_precision_place_kd_v1.py"
)

OUTPUT = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "feasibility/"
    "single_pair_gradient_smoke.json"
)


def load_old():
    spec = importlib.util.spec_from_file_location(
        "precision_place_old_trainer",
        OLD_TRAINER,
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            "Could not load old trainer."
        )

    module = importlib.util.module_from_spec(
        spec
    )

    sys.modules[
        spec.name
    ] = module

    spec.loader.exec_module(
        module
    )

    if not hasattr(
        module,
        "load_old_trainer",
    ):
        raise RuntimeError(
            "Precision-place trainer does not expose "
            "load_old_trainer()."
        )

    helper = (
        module.load_old_trainer()
    )

    if not hasattr(
        helper,
        "build_training_batch",
    ):
        raise RuntimeError(
            "Loaded helper does not expose "
            "build_training_batch()."
        )

    return helper


def rms(x):
    return float(
        torch.sqrt(
            torch.mean(
                x.float() ** 2
            )
        )
        .detach()
        .cpu()
    )


def grad_norm(policy):
    total = None
    tensors = 0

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

            tensors += 1

    if total is None:
        return 0.0, 0

    return (
        float(
            torch.sqrt(total)
            .cpu()
        ),
        tensors,
    )


def gather_pair(
    batch,
    indices,
    full_n,
):
    index = torch.tensor(
        indices,
        dtype=torch.long,
        device="cuda",
    )

    result = {}

    for key, value in batch.items():
        if (
            torch.is_tensor(value)
            and value.ndim > 0
            and value.shape[0] == full_n
        ):
            result[key] = (
                value.index_select(
                    0,
                    index,
                )
            )
        else:
            result[key] = value

    return result


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    old = load_old()

    device = torch.device(
        "cuda"
    )

    with np.load(
        DATA,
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
            - set(data.files)
        )

        if missing:
            raise RuntimeError(
                f"Missing keys: {sorted(missing)}"
            )

        xs = np.asarray(
            data["object_x_m"],
            dtype=np.float64,
        )

        vids = np.asarray(
            data["variation_ids"]
        ).astype(str)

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

        i240 = find_index(
            0.240,
            "v00",
        )

        i260 = find_index(
            0.260,
            "v00",
        )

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
            old.make_pre_post_processors(
                policy_cfg=policy.config,
                pretrained_path=str(
                    BASE
                ),
                preprocessor_overrides={
                    "device_processor": {
                        "device": "cuda",
                    },
                },
            )
        )

        matched = (
            old.build_training_batch(
                data=data,
                target_key=(
                    "target_matched_control"
                ),
                preprocessor=preprocessor,
                device=device,
            )
        )

        alpha100 = (
            old.build_training_batch(
                data=data,
                target_key=(
                    "target_cross_response_alpha100"
                ),
                preprocessor=preprocessor,
                device=device,
            )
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

        teacher_response = (
            alpha100["action"][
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
            len(xs),
        )

        policy.train()

        policy.zero_grad(
            set_to_none=True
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

        generator = torch.Generator(
            device=device
        )

        generator.manual_seed(
            20270110
        )

        one_noise = torch.randn(
            (
                1,
                int(
                    policy.config
                    .chunk_size
                ),
                int(
                    policy.config
                    .max_action_dim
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

        torch.cuda.reset_peak_memory_stats(
            device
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
                "Sampled action has no gradient."
            )

        student_response = (
            sampled[1]
            - sampled[0]
        )

        response_loss = (
            F.mse_loss(
                student_response,
                teacher_response,
            )
        )

        if not torch.isfinite(
            response_loss
        ):
            raise RuntimeError(
                "Non-finite response loss."
            )

        response_loss.backward()

        gnorm, grad_tensors = (
            grad_norm(policy)
        )

        if (
            not math.isfinite(
                gnorm
            )
            or gnorm <= 0.0
        ):
            raise RuntimeError(
                f"Invalid gradient norm: {gnorm}"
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

            "diagnostic":
                "single_pair_direct_action_response_gradient",

            "variation_id":
                "v00",

            "reference_x_m":
                0.240,

            "target_x_m":
                0.260,

            "reference_index":
                i240,

            "target_index":
                i260,

            "teacher_response_rms_normalized":
                rms(
                    teacher_response
                ),

            "student_response_rms_normalized":
                rms(
                    student_response
                ),

            "response_error_rms_normalized":
                rms(
                    student_response
                    - teacher_response
                ),

            "response_loss":
                float(
                    response_loss
                    .detach()
                    .cpu()
                ),

            "sampled_action_requires_grad":
                bool(
                    sampled.requires_grad
                ),

            "gradient_norm":
                gnorm,

            "gradient_tensor_count":
                grad_tensors,

            "peak_cuda_memory_gib":
                float(
                    peak_gib
                ),

            "optimizer_step_performed":
                False,

            "weights_modified":
                False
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
            json.dumps(
                result,
                indent=2,
                sort_keys=True,
            )
        )

        print()
        print(
            "DIRECT RESPONSE GRADIENT SMOKE: PASS"
        )


if __name__ == "__main__":
    main()
