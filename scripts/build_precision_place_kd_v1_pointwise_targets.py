#!/usr/bin/env python3

import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault(
    "CUBLAS_WORKSPACE_CONFIG",
    ":4096:8",
)

import numpy as np
import torch

import precision_place_eval_common as common
from lerobot.policies.pi05.modeling_pi05 import PI05Policy


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "precision_place_kd_v1_protocol.json"
)

SOURCE_DATA = (
    ROOT
    / "results/precision_place_kd_v1/"
    "training_data/training_samples.npz"
)

SOURCE_METADATA = (
    ROOT
    / "results/precision_place_kd_v1/"
    "training_data/metadata.json"
)

TEACHER_CHECKPOINT = (
    ROOT
    / "outputs/train/"
    "pi05_precision_place_v2_no_msaa/"
    "checkpoints/030000/pretrained_model"
)

OUTPUT_DIR = (
    ROOT
    / "results/precision_place_kd_v1/"
    "pointwise_kd_targets"
)

PI05_WRAPPER = (
    ROOT
    / "scripts/"
    "evaluate_pi05_precision_place_v2_no_msaa.py"
)

COMMON_EVALUATOR = (
    ROOT
    / "scripts/"
    "precision_place_eval_common.py"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def rms(array) -> float:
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


def load_json(path: Path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def validate_source(
    source,
    protocol,
    source_metadata,
):
    cfg = protocol[
        "training_samples"
    ]

    expected_n = int(
        cfg["sample_count"]
    )

    required = {
        "object_x_m":
            (expected_n,),
        "variation_ids":
            (expected_n,),
        "source_episode_indices":
            (expected_n,),
        "source_global_indices":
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
        "target_matched_control":
            (
                expected_n,
                50,
                6,
            ),
    }

    for key, expected in required.items():
        if key not in source.files:
            raise RuntimeError(
                f"Missing source key: {key}"
            )

        actual = source[key].shape

        if actual != expected:
            raise RuntimeError(
                f"{key}: expected "
                f"{expected}, got {actual}"
            )

    actual_source_hash = sha256_file(
        SOURCE_DATA
    )

    recorded_source_hash = (
        source_metadata[
            "training_samples_sha256"
        ]
    )

    if actual_source_hash != (
        recorded_source_hash
    ):
        raise RuntimeError(
            "Frozen training-data hash "
            "mismatch."
        )

    xs = source[
        "object_x_m"
    ].astype(np.float64)

    expected_counts = {
        0.220: 20,
        0.240: 20,
        0.260: 20,
    }

    actual_counts = {
        x: int(
            np.sum(
                np.isclose(xs, x)
            )
        )
        for x in expected_counts
    }

    if actual_counts != expected_counts:
        raise RuntimeError(
            "Unexpected source position "
            f"counts: {actual_counts}"
        )

    for forbidden in (
        0.230,
        0.250,
    ):
        if np.any(
            np.isclose(
                xs,
                forbidden,
            )
        ):
            raise RuntimeError(
                "Forbidden evaluation "
                f"x={forbidden:.3f} leaked "
                "into KD source data."
            )


def build_observation(
    *,
    state,
    top,
    wrist,
):
    return {
        "observation.state":
            np.ascontiguousarray(
                state,
                dtype=np.float32,
            ),
        "observation.images.top":
            np.ascontiguousarray(
                top,
                dtype=np.uint8,
            ),
        "observation.images.wrist":
            np.ascontiguousarray(
                wrist,
                dtype=np.uint8,
            ),
    }


def predict_chunk(
    *,
    policy,
    preprocessor,
    postprocessor,
    device,
    instruction,
    observation,
    noise,
):
    policy.reset()
    preprocessor.reset()
    postprocessor.reset()

    batch = common.process_observation(
        observation=observation,
        preprocessor=preprocessor,
        device=device,
        instruction=instruction,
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

    for path in (
        PROTOCOL_PATH,
        SOURCE_DATA,
        SOURCE_METADATA,
        TEACHER_CHECKPOINT,
        PI05_WRAPPER,
        COMMON_EVALUATOR,
    ):
        if not path.exists():
            raise RuntimeError(
                f"Missing source: {path}"
            )

    protocol = load_json(
        PROTOCOL_PATH
    )

    source_metadata = load_json(
        SOURCE_METADATA
    )

    if protocol["id"] != (
        "precision_place_kd_v1"
    ):
        raise RuntimeError(
            "Unexpected protocol id."
        )

    instruction = (
        protocol[
            "training_samples"
        ][
            "instruction"
        ]
    )

    if instruction != (
        "Place the object inside "
        "the target region."
    ):
        raise RuntimeError(
            f"Unexpected instruction: "
            f"{instruction!r}"
        )

    if common.ROBOT_TYPE != (
        "so101_mujoco"
    ):
        raise RuntimeError(
            "Unexpected ROBOT_TYPE: "
            f"{common.ROBOT_TYPE}"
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
            "Unexpected teacher seeds: "
            f"{seeds}"
        )

    if target_cfg[
        "aggregation"
    ] != (
        "arithmetic_mean_across_"
        "teacher_seeds"
    ):
        raise RuntimeError(
            "Unexpected aggregation."
        )

    if not bool(
        target_cfg[
            "same_noise_tensor_for_all_"
            "observations_within_seed"
        ]
    ):
        raise RuntimeError(
            "Protocol requires fixed "
            "noise per seed."
        )

    with np.load(
        SOURCE_DATA,
        allow_pickle=False,
    ) as source:
        validate_source(
            source,
            protocol,
            source_metadata,
        )

        source_arrays = {
            key: source[key].copy()
            for key in source.files
        }

    n = int(
        source_arrays[
            "observation_state"
        ].shape[0]
    )

    if n != 60:
        raise RuntimeError(
            f"Expected 60 samples, got {n}"
        )

    device = torch.device(
        "cuda"
    )

    common.seed_rollout_rngs(
        20261100
    )

    print(
        "=== LOAD PI0.5 "
        "PRECISION-PLACE TEACHER ==="
    )
    print(
        "checkpoint:",
        TEACHER_CHECKPOINT,
    )

    policy = (
        PI05Policy
        .from_pretrained(
            str(
                TEACHER_CHECKPOINT
            )
        )
        .to(device)
    )

    policy.eval()

    if int(
        policy.config.chunk_size
    ) != 50:
        raise RuntimeError(
            "Expected chunk_size=50, "
            f"got {policy.config.chunk_size}"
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

    model_state_hash = (
        common.model_state_sha256(
            policy
        )
    )

    (
        preprocessor,
        postprocessor,
    ) = common.build_processors(
        policy=policy,
        checkpoint=TEACHER_CHECKPOINT,
        device=device,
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
        generator = torch.Generator(
            device=device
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
            noise
            .detach()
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

    print()
    print(
        "=== DETERMINISTIC "
        "REFERENCE CHECK ==="
    )

    first_observation = (
        build_observation(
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
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        instruction=instruction,
        observation=first_observation,
        noise=noise_by_seed[
            seeds[0]
        ],
    )

    check_b = predict_chunk(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        instruction=instruction,
        observation=first_observation,
        noise=noise_by_seed[
            seeds[0]
        ],
    )

    deterministic_diff = float(
        np.max(
            np.abs(
                check_a
                - check_b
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

    teacher_actions = np.empty(
        (
            n,
            len(seeds),
            50,
            6,
        ),
        dtype=np.float32,
    )

    print()
    print(
        "=== GENERATE 240 "
        "TEACHER ACTION CHUNKS ==="
    )

    for sample_index in range(n):
        observation = (
            build_observation(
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

        for seed_index, seed in (
            enumerate(seeds)
        ):
            teacher_actions[
                sample_index,
                seed_index,
            ] = predict_chunk(
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                instruction=instruction,
                observation=observation,
                noise=noise_by_seed[
                    seed
                ],
            )

        print(
            f"[{sample_index + 1:02d}/"
            f"{n:02d}] "
            f"x="
            f"{float(source_arrays['object_x_m'][sample_index]):.3f} "
            f"variation="
            f"{source_arrays['variation_ids'][sample_index]} "
            "done"
        )

    target = (
        teacher_actions
        .astype(np.float64)
        .mean(axis=1)
        .astype(np.float32)
    )

    if target.shape != (
        60,
        50,
        6,
    ):
        raise RuntimeError(
            "Unexpected KD target "
            f"shape: {target.shape}"
        )

    if not np.isfinite(
        target
    ).all():
        raise RuntimeError(
            "Non-finite KD target."
        )

    matched = source_arrays[
        "target_matched_control"
    ]

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    combined = dict(
        source_arrays
    )

    combined[
        "target_naive_pointwise_kd"
    ] = target

    combined_path = (
        OUTPUT_DIR
        / "training_samples_with_"
        "pointwise_kd.npz"
    )

    np.savez_compressed(
        combined_path,
        **combined,
    )

    teacher_path = (
        OUTPUT_DIR
        / "teacher_actions_by_seed.npz"
    )

    np.savez_compressed(
        teacher_path,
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
        object_x_m=source_arrays[
            "object_x_m"
        ],
        variation_ids=source_arrays[
            "variation_ids"
        ],
    )

    summary_path = (
        OUTPUT_DIR
        / "target_summary.csv"
    )

    summary_rows = []

    for i in range(n):
        dispersion = (
            teacher_actions[i]
            .astype(np.float64)
            - target[i]
            .astype(np.float64)[
                None,
                ...,
            ]
        )

        summary_rows.append({
            "sample_index":
                i,
            "object_x_m":
                f"{float(source_arrays['object_x_m'][i]):.3f}",
            "variation_id":
                str(
                    source_arrays[
                        "variation_ids"
                    ][i]
                ),
            "target_rms":
                rms(target[i]),
            "teacher_seed_dispersion_rms":
                rms(dispersion),
            "kd_vs_demo_rms":
                rms(
                    target[i]
                    - matched[i]
                ),
            "target_min":
                float(
                    target[i].min()
                ),
            "target_max":
                float(
                    target[i].max()
                ),
        })

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    source_hash_path = (
        OUTPUT_DIR
        / "source_inputs.sha256"
    )

    source_hash_lines = []

    for path in (
        PROTOCOL_PATH,
        SOURCE_DATA,
        SOURCE_METADATA,
        COMMON_EVALUATOR,
        PI05_WRAPPER,
    ):
        source_hash_lines.append(
            f"{sha256_file(path)}  "
            f"{path.relative_to(ROOT)}"
        )

    source_hash_path.write_text(
        "\n".join(
            source_hash_lines
        )
        + "\n",
        encoding="utf-8",
    )

    metadata = {
        "artifact":
            "precision_place_kd_v1_"
            "pointwise_targets",
        "protocol_id":
            protocol["id"],
        "task":
            instruction,
        "robot_type":
            common.ROBOT_TYPE,
        "sample_count":
            n,
        "teacher_model":
            "pi05",
        "teacher_checkpoint":
            str(
                TEACHER_CHECKPOINT
                .relative_to(ROOT)
            ),
        "teacher_model_state_sha256":
            model_state_hash,
        "teacher_noise_seeds":
            seeds,
        "same_noise_tensor_for_all_"
        "observations_within_seed":
            True,
        "teacher_action_count":
            int(
                n
                * len(seeds)
            ),
        "teacher_actions_shape":
            [
                n,
                len(seeds),
                50,
                6,
            ],
        "target_shape":
            [
                n,
                50,
                6,
            ],
        "chunk_size":
            50,
        "postprocessed_action_dim":
            6,
        "max_action_dim":
            int(
                policy.config
                .max_action_dim
            ),
        "action_space":
            target_cfg[
                "action_space"
            ],
        "action_clipping":
            target_cfg[
                "action_clipping"
            ],
        "aggregation":
            "arithmetic mean across "
            "four teacher seeds",
        "aggregation_accumulator_dtype":
            "float64",
        "output_dtype":
            "float32",
        "deterministic_check_max_abs_diff":
            deterministic_diff,
        "noise_metadata":
            noise_metadata,
        "source_training_data":
            str(
                SOURCE_DATA
                .relative_to(ROOT)
            ),
        "source_training_data_sha256":
            sha256_file(
                SOURCE_DATA
            ),
        "forbidden_x_0230_used":
            False,
        "forbidden_x_0250_used":
            False,
        "target_selection_based_on_"
        "teacher_output":
            False,
        "combined_training_data_sha256":
            sha256_file(
                combined_path
            ),
        "teacher_actions_sha256":
            sha256_file(
                teacher_path
            ),
        "target_summary_sha256":
            sha256_file(
                summary_path
            ),
        "source_inputs_sha256":
            sha256_file(
                source_hash_path
            ),
    }

    metadata_path = (
        OUTPUT_DIR
        / "metadata.json"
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

    print()
    print("=== COMPLETE ===")
    print(
        "teacher actions:",
        teacher_actions.shape,
    )
    print(
        "pointwise target:",
        target.shape,
    )
    print(
        "deterministic max diff:",
        deterministic_diff,
    )
    print(
        "combined:",
        combined_path,
    )
    print(
        "teacher by seed:",
        teacher_path,
    )
    print(
        "summary:",
        summary_path,
    )
    print(
        "metadata:",
        metadata_path,
    )


if __name__ == "__main__":
    main()
