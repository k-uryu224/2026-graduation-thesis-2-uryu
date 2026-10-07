#!/usr/bin/env python3
"""Closed-loop SmolVLA evaluation for frozen precision placement v2 no-MSAA."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    from . import precision_place_eval_direct_response_v3_common as common
except ImportError:
    import precision_place_eval_direct_response_v3_common as common

DEFAULT_CHECKPOINT = (
    common.ROOT / "outputs/train/smolvla_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"
)

RENAME_MAP = {
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_cli(
        parser,
        default_checkpoint=DEFAULT_CHECKPOINT,
        default_protocol=DEFAULT_PROTOCOL,
    )
    return parser.parse_args()

DEFAULT_PROTOCOL = (
    common.ROOT / "configs/evaluation/precision_place_direct_response_kd_v3_development.yaml"
)


def load_policy(config: common.EvalConfig, device):
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(str(config.checkpoint))
    policy = policy.to(device)
    policy.eval()
    model_state_sha256 = common.model_state_sha256(policy)

    preprocessor, postprocessor = common.build_processors(
        policy=policy,
        checkpoint=config.checkpoint,
        device=device,
        preprocessor_overrides={
            "rename_observations_processor": {
                "rename_map": RENAME_MAP,
            },
        },
    )

    return policy, preprocessor, postprocessor, model_state_sha256


def predict_chunk(batch, policy, noise_generator):
    import torch

    noise_shape = (
        1,
        policy.config.chunk_size,
        policy.config.max_action_dim,
    )
    chunk_noise = torch.randn(
        noise_shape,
        generator=noise_generator,
        device=next(policy.parameters()).device,
        dtype=torch.float32,
    )
    return policy.predict_action_chunk(batch, noise=chunk_noise), chunk_noise


def main() -> None:
    common.run_evaluation(
        args=parse_args(),
        model_name="smolvla",
        load_policy=load_policy,
        predict_chunk=predict_chunk,
        preprocessor_overrides_note={
            "rename_observations_processor": {
                "rename_map": RENAME_MAP,
            },
        },
    )


if __name__ == "__main__":
    main()
