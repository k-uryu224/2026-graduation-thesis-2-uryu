#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.policies.factory import (
    make_pre_post_processors,
)
from lerobot.policies.smolvla.modeling_smolvla import (
    SmolVLAPolicy,
)


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = (
    ROOT
    / "configs/training/"
      "precision_place_phase_response_kd_v1_lambda_calibration.json"
)

WRAPPER = (
    ROOT
    / "scripts/"
      "train_smolvla_precision_place_kd_v1.py"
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


def load_helper():
    spec = (
        importlib.util
        .spec_from_file_location(
            "phase_response_kd_v1_wrapper",
            WRAPPER,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            "Could not load wrapper."
        )

    wrapper = (
        importlib.util
        .module_from_spec(spec)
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

    for name in [
        "build_training_batch",
        "set_all_seeds",
        "count_parameters",
    ]:
        if not hasattr(
            helper,
            name,
        ):
            raise RuntimeError(
                f"Helper missing: {name}"
            )

    return helper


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
            torch.sqrt(
                total
            ).cpu()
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

    if data[
        "target_phase_teacher_mean_physical"
    ].shape != (40, 50, 6):
        raise RuntimeError(
            "Unexpected teacher target shape."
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

    for i in range(20):
        a = 2 * i
        b = a + 1

        expected = f"p{i:02d}"

        if (
            ids[a] != expected
            or ids[b] != expected
        ):
            raise RuntimeError(
                f"Bad pair order: {i}"
            )

        if not np.isclose(
            xs[a],
            0.240,
            atol=1e-6,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"Bad reference x: {i}"
            )

        if not np.isclose(
            xs[b],
            0.260,
            atol=1e-6,
            rtol=0.0,
        ):
            raise RuntimeError(
                f"Bad target x: {i}"
            )

    if not np.all(
        phases == "t3"
    ):
        raise RuntimeError(
            "Non-t3 sample present."
        )


def main():
    cfg = json.loads(
        PROTOCOL.read_text(
            encoding="utf-8"
        )
    )

    base = (
        ROOT
        / cfg["base_checkpoint"]
    )

    demo_path = (
        ROOT
        / cfg["demo_data"]
    )

    phase_path = (
        ROOT
        / cfg["phase_response_data"]
    )

    output = (
        ROOT
        / cfg["output"]
    )

    if output.exists():
        raise RuntimeError(
            f"Output already exists: {output}"
        )

    for path in [
        base,
        demo_path,
        phase_path,
    ]:
        if not path.exists():
            raise RuntimeError(
                f"Missing: {path}"
            )

    demo_seed = int(
        cfg["demo_seed"]
    )

    response_seed_base = int(
        cfg["response_noise_seed_base"]
    )

    if demo_seed != 20261110:
        raise RuntimeError(
            "Demo seed changed."
        )

    if response_seed_base != 20270320:
        raise RuntimeError(
            "Response seed base changed."
        )

    if cfg[
        "candidate_multipliers"
    ] != {
        "lambda_025": 0.25,
        "lambda_050": 0.5,
        "lambda_100": 1.0,
    }:
        raise RuntimeError(
            "Candidate multipliers changed."
        )

    helper = load_helper()

    device = torch.device(
        "cuda"
    )

    helper.set_all_seeds(
        demo_seed
    )

    policy = (
        SmolVLAPolicy
        .from_pretrained(
            str(base)
        )
        .to(device)
    )

    (
        preprocessor,
        _postprocessor,
    ) = make_pre_post_processors(
        policy_cfg=policy.config,
        pretrained_path=str(base),
        preprocessor_overrides={
            "device_processor": {
                "device": "cuda",
            },
        },
    )

    with (
        np.load(
            demo_path,
            allow_pickle=False,
        ) as demo_data,
        np.load(
            phase_path,
            allow_pickle=False,
        ) as phase_data,
    ):
        validate_phase_data(
            phase_data
        )

        matched = (
            helper.build_training_batch(
                data=demo_data,
                target_key=(
                    cfg["demo_target"]
                ),
                preprocessor=preprocessor,
                device=device,
            )
        )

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

        if matched[
            "action"
        ].shape != (60, 50, 6):
            raise RuntimeError(
                "Unexpected demo batch shape."
            )

        if phase_batch[
            "action"
        ].shape != (40, 50, 6):
            raise RuntimeError(
                "Unexpected phase batch shape."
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

        total_params, trainable_params = (
            helper.count_parameters(
                policy
            )
        )

        policy.train()

        # ==================================================
        # DEMO GRADIENT
        # Exact Direct-Response-v3 first-step schedule.
        # ==================================================

        policy.zero_grad(
            set_to_none=True
        )

        helper.set_all_seeds(
            demo_seed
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

            loss, _ = policy.forward(
                micro,
                noise=full_noise[
                    start:end
                ],
                time=full_time[
                    start:end
                ],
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
                "Invalid demo gradient norm."
            )

        # ==================================================
        # T3 PHASE-RESPONSE GRADIENT
        # Mean over the frozen 20 p00-p19 pairs.
        # ==================================================

        policy.zero_grad(
            set_to_none=True
        )

        helper.set_all_seeds(
            response_seed_base
        )

        torch.cuda.reset_peak_memory_stats(
            device
        )

        per_pair = []

        for pair_index in range(20):
            i240 = 2 * pair_index
            i260 = i240 + 1
            variation = f"p{pair_index:02d}"

            teacher_response = (
                phase_batch["action"][
                    i260,
                    :,
                    :action_dim,
                ]
                -
                phase_batch["action"][
                    i240,
                    :,
                    :action_dim,
                ]
            ).detach()

            pair = gather_pair(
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

            seed = (
                response_seed_base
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

            pair_loss = F.mse_loss(
                student_response,
                teacher_response,
            )

            if not torch.isfinite(
                pair_loss
            ):
                raise RuntimeError(
                    f"Non-finite response loss: {variation}"
                )

            (
                pair_loss
                / 20.0
            ).backward()

            physical_response = (
                phase_data[
                    "teacher_response_mean_physical"
                ][
                    pair_index
                ]
            )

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
                "teacher_response_rms_normalized":
                    rms(
                        teacher_response
                    ),
                "teacher_response_rms_physical":
                    float(
                        np.sqrt(
                            np.mean(
                                physical_response
                                .astype(
                                    np.float64
                                ) ** 2
                            )
                        )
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
            or response_grad_norm <= 0.0
        ):
            raise RuntimeError(
                "Invalid phase-response gradient norm."
            )

        lambda_ref = (
            demo_grad_norm
            / response_grad_norm
        )

        multipliers = cfg[
            "candidate_multipliers"
        ]

        candidates = {
            key:
                float(multiplier)
                * lambda_ref
            for key, multiplier
            in multipliers.items()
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
            cfg["experiment_id"],
        "calibration":
            "base_checkpoint_phase_response_gradient_scale",
        "phase":
            "t3",
        "base_checkpoint":
            cfg["base_checkpoint"],
        "demo_data":
            cfg["demo_data"],
        "phase_response_data":
            cfg["phase_response_data"],
        "demo_seed":
            demo_seed,
        "response_seed_base":
            response_seed_base,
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
        "candidate_multipliers":
            multipliers,
        "total_parameters":
            total_params,
        "trainable_parameters":
            trainable_params,
        "peak_cuda_memory_gib":
            float(peak_gib),
        "optimizer_step_performed":
            False,
        "weights_modified":
            False,
        "rollout_results_used":
            False,
        "protocol":
            str(
                PROTOCOL.relative_to(
                    ROOT
                )
            ),
        "protocol_sha256":
            sha256_file(
                PROTOCOL
            ),
        "phase_data_sha256":
            sha256_file(
                phase_path
            ),
        "per_pair":
            per_pair,
    }

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output.write_text(
        json.dumps(
            result,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "=== PHASE RESPONSE KD V1 "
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
        "phase response loss mean:",
        response_loss_mean,
    )

    print(
        "phase response gradient norm:",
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
        "PHASE RESPONSE KD V1 "
        "LAMBDA CALIBRATION: PASS"
    )


if __name__ == "__main__":
    main()
