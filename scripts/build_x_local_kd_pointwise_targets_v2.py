#!/usr/bin/env python3

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "x_local_kd_screening_v2_protocol.json"
)

SOURCE_DATA = (
    ROOT
    / "results/x_local_kd_screening_v1/"
    "training_data/training_samples.npz"
)

TEACHER_CHECKPOINT = (
    ROOT
    / "outputs/train/pi05_teacher_dense_x_v2/"
    "checkpoints/030000/pretrained_model"
)

REFERENCE_SCRIPT = (
    ROOT
    / "scripts/check_pi05_action_chunk.py"
)

OUTPUT_DIR = (
    ROOT
    / "results/x_local_kd_screening_v2/"
    "pointwise_kd_targets"
)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def rms(array):
    x = np.asarray(
        array,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(x)
            )
        )
    )


def load_reference_module():
    spec = (
        importlib.util
        .spec_from_file_location(
            "pi05_action_chunk_reference",
            REFERENCE_SCRIPT,
        )
    )

    if (
        spec is None
        or spec.loader is None
    ):
        raise RuntimeError(
            f"Could not import "
            f"{REFERENCE_SCRIPT}"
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

    return module


def build_reference_sample(
    *,
    state,
    top,
    wrist,
):
    top_tensor = (
        torch.from_numpy(
            np.ascontiguousarray(
                top
            )
        )
        .permute(2, 0, 1)
        .contiguous()
    )

    wrist_tensor = (
        torch.from_numpy(
            np.ascontiguousarray(
                wrist
            )
        )
        .permute(2, 0, 1)
        .contiguous()
    )

    state_tensor = (
        torch.from_numpy(
            np.ascontiguousarray(
                state,
                dtype=np.float32,
            )
        )
    )

    return {
        "observation.images.top":
            top_tensor,
        "observation.images.wrist":
            wrist_tensor,
        "observation.state":
            state_tensor,
    }


def predict_chunk(
    *,
    ref,
    policy,
    preprocessor,
    postprocessor,
    device,
    sample,
    noise,
):
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    batch = (
        ref.build_processed_batch(
            sample=sample,
            preprocessor=preprocessor,
            device=device,
        )
    )

    with torch.inference_mode():
        raw_chunk = (
            policy.predict_action_chunk(
                batch,
                noise=noise.clone(),
            )
        )

        processed_chunk = (
            postprocessor(
                raw_chunk.clone()
            )
        )

    action = (
        processed_chunk[0]
        .detach()
        .cpu()
        .numpy()
        .astype(
            np.float32,
            copy=True,
        )
    )

    expected = (
        int(
            policy.config.chunk_size
        ),
        6,
    )

    if action.shape != expected:
        raise RuntimeError(
            "Unexpected postprocessed "
            f"action shape: {action.shape}; "
            f"expected {expected}"
        )

    if not np.isfinite(
        action
    ).all():
        raise RuntimeError(
            "Non-finite teacher action."
        )

    return action


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: "
            f"{OUTPUT_DIR}"
        )

    protocol = json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    target_cfg = protocol[
        "teacher_target_generation"
    ]

    seeds = [
        int(seed)
        for seed in target_cfg[
            "noise_seeds"
        ]
    ]

    if seeds != [
        20261101,
        20261102,
        20261103,
        20261104,
    ]:
        raise RuntimeError(
            f"Unexpected teacher seeds: "
            f"{seeds}"
        )

    if (
        protocol[
            "optimization"
        ][
            "steps"
        ]
        != 15
    ):
        raise RuntimeError(
            "Expected frozen "
            "15-step update budget."
        )

    ref = (
        load_reference_module()
    )

    if (
        ref.TASK
        != "Pick up the object."
    ):
        raise RuntimeError(
            f"Unexpected TASK: "
            f"{ref.TASK}"
        )

    if (
        ref.ROBOT_TYPE
        != "so101_mujoco"
    ):
        raise RuntimeError(
            "Unexpected ROBOT_TYPE: "
            f"{ref.ROBOT_TYPE}"
        )

    device = torch.device(
        "cuda"
    )

    print(
        "=== LOAD PI0.5 TEACHER ==="
    )

    policy = (
        ref.PI05Policy
        .from_pretrained(
            str(
                TEACHER_CHECKPOINT
            )
        )
    )

    policy = policy.to(
        device
    )

    policy.eval()

    if (
        int(
            policy.config.chunk_size
        )
        != 50
    ):
        raise RuntimeError(
            "Expected chunk_size=50, "
            f"got "
            f"{policy.config.chunk_size}"
        )

    action_dim = int(
        policy.config
        .output_features[
            "action"
        ]
        .shape[0]
    )

    if action_dim != 6:
        raise RuntimeError(
            "Expected action_dim=6, "
            f"got {action_dim}"
        )

    (
        preprocessor,
        postprocessor,
    ) = (
        ref.make_pre_post_processors(
            policy_cfg=policy.config,
            pretrained_path=str(
                TEACHER_CHECKPOINT
            ),
            preprocessor_overrides={
                "device_processor": {
                    "device": "cuda",
                },
            },
        )
    )

    noise_shape = (
        1,
        int(
            policy.config.chunk_size
        ),
        int(
            policy.config.max_action_dim
        ),
    )

    print(
        "noise shape:",
        noise_shape,
    )

    noise_by_seed = {}
    noise_metadata = {}

    for seed in seeds:
        generator = (
            torch.Generator(
                device=device
            )
        )

        generator.manual_seed(
            seed
        )

        noise = torch.randn(
            noise_shape,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )

        noise_by_seed[
            seed
        ] = noise

        noise_cpu = (
            noise.detach()
            .cpu()
            .numpy()
            .astype(
                np.float32,
                copy=False,
            )
        )

        noise_metadata[
            str(seed)
        ] = {
            "sha256":
                hashlib.sha256(
                    noise_cpu.tobytes(
                        order="C"
                    )
                ).hexdigest(),
            "mean":
                float(
                    noise_cpu.mean()
                ),
            "std":
                float(
                    noise_cpu.std()
                ),
        }

    with np.load(
        SOURCE_DATA,
        allow_pickle=False,
    ) as source:
        required = {
            "object_x_m",
            "variation_ids",
            "source_episode_indices",
            "source_global_indices",
            "observation_state",
            "observation_images_top",
            "observation_images_wrist",
            "target_matched_control",
        }

        missing = (
            required
            - set(
                source.files
            )
        )

        if missing:
            raise RuntimeError(
                f"Missing source keys: "
                f"{sorted(missing)}"
            )

        source_arrays = {
            key:
                source[key].copy()
            for key in source.files
        }

    n = int(
        source_arrays[
            "observation_state"
        ].shape[0]
    )

    if n != 25:
        raise RuntimeError(
            f"Expected 25 samples, "
            f"got {n}"
        )

    if (
        source_arrays[
            "observation_state"
        ].shape
        != (25, 6)
    ):
        raise RuntimeError(
            "Unexpected state shape."
        )

    if (
        source_arrays[
            "observation_images_top"
        ].shape
        != (
            25,
            480,
            640,
            3,
        )
    ):
        raise RuntimeError(
            "Unexpected top-image shape."
        )

    if (
        source_arrays[
            "observation_images_wrist"
        ].shape
        != (
            25,
            480,
            640,
            3,
        )
    ):
        raise RuntimeError(
            "Unexpected wrist-image shape."
        )

    if (
        source_arrays[
            "target_matched_control"
        ].shape
        != (
            25,
            50,
            6,
        )
    ):
        raise RuntimeError(
            "Unexpected demo-target shape."
        )

    xs = source_arrays[
        "object_x_m"
    ].astype(
        np.float64
    )

    if np.any(
        np.isclose(
            xs,
            0.235,
        )
    ):
        raise RuntimeError(
            "Forbidden x=0.235 found."
        )

    if np.any(
        np.isclose(
            xs,
            0.245,
        )
    ):
        raise RuntimeError(
            "Forbidden x=0.245 found."
        )

    teacher_actions = np.empty(
        (
            25,
            len(seeds),
            50,
            6,
        ),
        dtype=np.float32,
    )

    print()
    print(
        "=== DETERMINISTIC "
        "REFERENCE CHECK ==="
    )

    first_sample = (
        build_reference_sample(
            state=source_arrays[
                "observation_state"
            ][0],
            top=source_arrays[
                "observation_images_top"
            ][0],
            wrist=source_arrays[
                "observation_images_wrist"
            ][0],
        )
    )

    check_a = predict_chunk(
        ref=ref,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        sample=first_sample,
        noise=noise_by_seed[
            seeds[0]
        ],
    )

    check_b = predict_chunk(
        ref=ref,
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        sample=first_sample,
        noise=noise_by_seed[
            seeds[0]
        ],
    )

    deterministic_diff = float(
        np.max(
            np.abs(
                check_a - check_b
            )
        )
    )

    print(
        "max_abs_diff:",
        deterministic_diff,
    )

    if deterministic_diff > 1e-6:
        raise RuntimeError(
            "Fixed-noise PI0.5 "
            "inference is not "
            "deterministic."
        )

    print()
    print(
        "=== GENERATE 100 "
        "TEACHER ACTION CHUNKS ==="
    )

    for sample_index in range(
        n
    ):
        sample = (
            build_reference_sample(
                state=source_arrays[
                    "observation_state"
                ][sample_index],
                top=source_arrays[
                    "observation_images_top"
                ][sample_index],
                wrist=source_arrays[
                    "observation_images_wrist"
                ][sample_index],
            )
        )

        for seed_index, seed in enumerate(
            seeds
        ):
            teacher_actions[
                sample_index,
                seed_index,
            ] = predict_chunk(
                ref=ref,
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                sample=sample,
                noise=noise_by_seed[
                    seed
                ],
            )

        print(
            f"[{sample_index + 1:02d}/25] "
            f"x="
            f"{float(xs[sample_index]):.3f} "
            f"variation="
            f"{source_arrays['variation_ids'][sample_index]} "
            "done"
        )

    target = (
        teacher_actions
        .astype(
            np.float64
        )
        .mean(
            axis=1
        )
        .astype(
            np.float32
        )
    )

    if target.shape != (
        25,
        50,
        6,
    ):
        raise RuntimeError(
            f"Unexpected KD target "
            f"shape: {target.shape}"
        )

    if not np.isfinite(
        target
    ).all():
        raise RuntimeError(
            "Non-finite KD target."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    combined = dict(
        source_arrays
    )

    if (
        "target_naive_pointwise_kd"
        in combined
    ):
        raise RuntimeError(
            "KD target key already exists "
            "in source data."
        )

    combined[
        "target_naive_pointwise_kd"
    ] = target

    np.savez_compressed(
        OUTPUT_DIR
        / "training_samples_with_pointwise_kd.npz",
        **combined,
    )

    np.savez_compressed(
        OUTPUT_DIR
        / "teacher_actions_by_seed.npz",
        teacher_noise_seeds=np.asarray(
            seeds,
            dtype=np.int64,
        ),
        teacher_actions_by_seed=(
            teacher_actions
        ),
        target_naive_pointwise_kd=(
            target
        ),
        object_x_m=(
            source_arrays[
                "object_x_m"
            ]
        ),
        variation_ids=(
            source_arrays[
                "variation_ids"
            ]
        ),
        source_episode_indices=(
            source_arrays[
                "source_episode_indices"
            ]
        ),
        source_global_indices=(
            source_arrays[
                "source_global_indices"
            ]
        ),
    )

    summary_rows = []

    demo = source_arrays[
        "target_matched_control"
    ].astype(
        np.float32
    )

    for i in range(
        n
    ):
        dispersion = rms(
            teacher_actions[i]
            - target[i][None, ...]
        )

        summary_rows.append(
            {
                "sample_index":
                    i,
                "object_x_m":
                    f"{float(xs[i]):.3f}",
                "variation_id":
                    str(
                        source_arrays[
                            "variation_ids"
                        ][i]
                    ),
                "target_rms":
                    rms(
                        target[i]
                    ),
                "teacher_seed_dispersion_rms":
                    dispersion,
                "kd_vs_demo_rms":
                    rms(
                        target[i]
                        - demo[i]
                    ),
                "target_min":
                    float(
                        target[i].min()
                    ),
                "target_max":
                    float(
                        target[i].max()
                    ),
            }
        )

    with (
        OUTPUT_DIR
        / "target_summary.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    git_commit = (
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

    metadata = {
        "artifact":
            "naive_pointwise_kd_targets",
        "experiment_id":
            "x_local_kd_screening_v2",
        "teacher_model":
            "pi05",
        "teacher_checkpoint":
            str(
                TEACHER_CHECKPOINT
                .relative_to(ROOT)
            ),
        "source_training_data":
            str(
                SOURCE_DATA
                .relative_to(ROOT)
            ),
        "reference_inference_script":
            str(
                REFERENCE_SCRIPT
                .relative_to(ROOT)
            ),
        "reference_inference_script_sha256":
            sha256_file(
                REFERENCE_SCRIPT
            ),
        "implementation_git_commit":
            git_commit,
        "sample_count":
            25,
        "teacher_noise_seeds":
            seeds,
        "teacher_action_count":
            100,
        "same_noise_tensor_for_all_observations_within_seed":
            True,
        "aggregation":
            "arithmetic mean across four teacher seeds",
        "aggregation_accumulator_dtype":
            "float64",
        "output_dtype":
            "float32",
        "action_space":
            "postprocessed physical action space before SmolVLA preprocessing",
        "action_clipping":
            "none",
        "teacher_actions_shape":
            list(
                teacher_actions.shape
            ),
        "target_shape":
            list(
                target.shape
            ),
        "task":
            ref.TASK,
        "robot_type":
            ref.ROBOT_TYPE,
        "chunk_size":
            int(
                policy.config.chunk_size
            ),
        "max_action_dim":
            int(
                policy.config.max_action_dim
            ),
        "postprocessed_action_dim":
            6,
        "deterministic_check_max_abs_diff":
            deterministic_diff,
        "noise_metadata":
            noise_metadata,
        "forbidden_x_0235_used":
            False,
        "forbidden_x_0245_used":
            False,
        "local_screening_used":
            False,
        "target_selection_based_on_teacher_output":
            False,
    }

    (
        OUTPUT_DIR
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "teacher_actions:",
        teacher_actions.shape,
    )

    print(
        "KD target:",
        target.shape,
    )

    print(
        "KD target RMS:",
        rms(target),
    )

    print(
        "KD-vs-demo RMS:",
        rms(
            target - demo
        ),
    )

    print()
    print(
        "PI05 POINT-WISE KD "
        "TARGET GENERATION PASSED"
    )


if __name__ == "__main__":
    main()
