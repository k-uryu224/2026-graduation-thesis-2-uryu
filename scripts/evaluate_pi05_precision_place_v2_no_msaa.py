#!/usr/bin/env python3
"""Closed-loop pi0.5 evaluation for frozen precision placement v2 no-MSAA."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

try:
    from . import precision_place_eval_common as common
except ImportError:
    import precision_place_eval_common as common

DEFAULT_CHECKPOINT = (
    common.ROOT / "outputs/train/pi05_precision_place_v2_no_msaa/checkpoints/030000/pretrained_model"
)

DEFAULT_PROTOCOL = (
    common.ROOT / "configs/evaluation/precision_place_v2_no_msaa.yaml"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    common.add_common_cli(
        parser,
        default_checkpoint=DEFAULT_CHECKPOINT,
        default_protocol=DEFAULT_PROTOCOL,
    )
    return parser.parse_args()


def load_policy(config: common.EvalConfig, device):
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    policy = PI05Policy.from_pretrained(str(config.checkpoint))
    policy = policy.to(device)
    policy.eval()
    model_state_sha256 = common.model_state_sha256(policy)

    preprocessor, postprocessor = common.build_processors(
        policy=policy,
        checkpoint=config.checkpoint,
        device=device,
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
        model_name="pi05",
        load_policy=load_policy,
        predict_chunk=predict_chunk,
    )


if __name__ == "__main__":
    main()
