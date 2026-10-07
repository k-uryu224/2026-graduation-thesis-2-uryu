#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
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
    / "configs/training/"
    "precision_place_response_kd_v1_protocol.json"
)

LOCAL_PATH = (
    ROOT
    / "results/precision_place_response_kd_v1/"
    "local_observations/local_observations.npz"
)

OLD_METADATA_PATH = (
    ROOT
    / "results/precision_place_kd_v1/"
    "pointwise_kd_targets/metadata.json"
)

OUTPUT_DIR = (
    ROOT
    / "results/precision_place_response_kd_v1/"
    "targets"
)

COMBINED_PATH = (
    OUTPUT_DIR
    / "training_samples_with_response_kd.npz"
)

TEACHER_PATH = (
    OUTPUT_DIR
    / "teacher_actions_and_responses.npz"
)

SUMMARY_PATH = (
    OUTPUT_DIR
    / "target_summary.csv"
)

METADATA_PATH = (
    OUTPUT_DIR
    / "metadata.json"
)

SOURCE_INPUTS_PATH = (
    OUTPUT_DIR
    / "source_inputs.sha256"
)

SEEDS = [
    20261101,
    20261102,
    20261103,
    20261104,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def rms(x) -> float:
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(x * x)
        )
    )


def raw_observation(
    data,
    index: int,
):
    return {
        "observation.state":
            np.asarray(
                data[
                    "observation_state"
                ][index],
                dtype=np.float32,
            ).copy(),

        "observation.images.top":
            np.asarray(
                data[
                    "observation_images_top"
                ][index],
                dtype=np.uint8,
            ).copy(),

        "observation.images.wrist":
            np.asarray(
                data[
                    "observation_images_wrist"
                ][index],
                dtype=np.uint8,
            ).copy(),
    }


def infer_teacher(
    *,
    policy,
    preprocessor,
    postprocessor,
    device,
    observation,
    noise,
    instruction: str,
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
            copy=False,
        )
    )

    if action.shape != (50, 6):
        raise RuntimeError(
            f"Unexpected action shape: "
            f"{action.shape}"
        )

    if not np.isfinite(
        action
    ).all():
        raise RuntimeError(
            "Non-finite teacher action."
        )

    return action


def main() -> None:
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

    teacher_cfg = protocol[
        "teacher_response"
    ]

    if (
        list(
            teacher_cfg[
                "noise_seeds"
            ]
        )
        != SEEDS
    ):
        raise RuntimeError(
            "Frozen Teacher seeds changed."
        )

    if (
        teacher_cfg[
            "same_noise_tensor_for_anchor_and_perturbed_observations_within_seed"
        ]
        is not True
    ):
        raise RuntimeError(
            "Same-noise pairing is required."
        )

    if (
        teacher_cfg[
            "target_clipping"
        ]
        != "none"
    ):
        raise RuntimeError(
            "Unexpected target clipping."
        )

    local = np.load(
        LOCAL_PATH,
        allow_pickle=False,
    )

    if (
        local[
            "observation_state"
        ].shape
        != (60, 6)
    ):
        raise RuntimeError(
            "Unexpected state shape."
        )

    if (
        local[
            "target_local_matched_control"
        ].shape
        != (60, 50, 6)
    ):
        raise RuntimeError(
            "Unexpected matched target shape."
        )

    expected_positions = (
        ["x_m005"] * 20
        + ["anchor"] * 20
        + ["x_p005"] * 20
    )

    actual_positions = [
        str(x)
        for x in local[
            "position_ids"
        ]
    ]

    if (
        actual_positions
        != expected_positions
    ):
        raise RuntimeError(
            "Unexpected local sample order."
        )

    for block_start in [
        0,
        20,
        40,
    ]:
        expected_variations = [
            f"v{i:02d}"
            for i in range(20)
        ]

        actual = [
            str(x)
            for x in local[
                "variation_ids"
            ][
                block_start:
                block_start + 20
            ]
        ]

        if (
            actual
            != expected_variations
        ):
            raise RuntimeError(
                "Unexpected variation order."
            )

    # Same robot state for each variation
    # across .255 / .260 / .265.
    max_cross_x_state_diff = 0.0

    for i in range(20):
        anchor = local[
            "observation_state"
        ][20 + i]

        for index in [
            i,
            40 + i,
        ]:
            diff = float(
                np.max(
                    np.abs(
                        local[
                            "observation_state"
                        ][index]
                        - anchor
                    )
                )
            )

            max_cross_x_state_diff = max(
                max_cross_x_state_diff,
                diff,
            )

    if (
        max_cross_x_state_diff
        > 1e-6
    ):
        raise RuntimeError(
            "Robot state changed across "
            "local x perturbations."
        )

    # The same anchor demo must be used
    # for all three x conditions.
    matched = np.asarray(
        local[
            "target_local_matched_control"
        ],
        dtype=np.float32,
    )

    max_matched_pair_diff = 0.0

    for i in range(20):
        anchor = matched[
            20 + i
        ]

        for index in [
            i,
            40 + i,
        ]:
            diff = float(
                np.max(
                    np.abs(
                        matched[index]
                        - anchor
                    )
                )
            )

            max_matched_pair_diff = max(
                max_matched_pair_diff,
                diff,
            )

    if (
        max_matched_pair_diff
        != 0.0
    ):
        raise RuntimeError(
            "Matched targets differ "
            "within a local pair."
        )

    print(
        "=== LOCAL INPUT FIREWALL ==="
    )
    print(
        "max cross-x state diff:",
        max_cross_x_state_diff,
    )
    print(
        "max matched target diff:",
        max_matched_pair_diff,
    )
    print(
        "image source:",
        "direct MuJoCo no-MSAA uint8 render",
    )

    old_metadata = json.loads(
        OLD_METADATA_PATH.read_text(
            encoding="utf-8"
        )
    )

    common.configure_deterministic_inference()

    device = torch.device(
        "cuda"
    )

    checkpoint = (
        ROOT
        / teacher_cfg[
            "teacher_checkpoint"
        ]
    ).resolve()

    print()
    print(
        "=== LOAD PI0.5 TEACHER ==="
    )
    print(
        "checkpoint:",
        checkpoint,
    )

    policy = (
        PI05Policy.from_pretrained(
            str(checkpoint)
        )
    )

    policy = policy.to(
        device
    )

    policy.eval()

    model_hash = (
        common.model_state_sha256(
            policy
        )
    )

    expected_model_hash = (
        old_metadata[
            "teacher_model_state_sha256"
        ]
    )

    if (
        model_hash
        != expected_model_hash
    ):
        raise RuntimeError(
            "Teacher checkpoint hash "
            "changed."
        )

    (
        preprocessor,
        postprocessor,
    ) = common.build_processors(
        policy=policy,
        checkpoint=checkpoint,
        device=device,
    )

    noise_shape = (
        1,
        policy.config.chunk_size,
        policy.config.max_action_dim,
    )

    if (
        noise_shape
        != (1, 50, 32)
    ):
        raise RuntimeError(
            f"Unexpected noise shape: "
            f"{noise_shape}"
        )

    print(
        "noise shape:",
        noise_shape,
    )

    noise_by_seed = {}
    noise_hashes = {}

    for seed in SEEDS:
        generator = (
            torch.Generator(
                device=device
            )
        )

        generator.manual_seed(
            int(seed)
        )

        noise = torch.randn(
            noise_shape,
            generator=generator,
            device=device,
            dtype=torch.float32,
        )

        noise_hash = (
            common.tensor_sha256(
                noise
            )
        )

        expected_hash = (
            old_metadata[
                "noise_metadata"
            ][str(seed)][
                "sha256"
            ]
        )

        if (
            noise_hash
            != expected_hash
        ):
            raise RuntimeError(
                "Teacher noise differs "
                f"for seed {seed}."
            )

        noise_by_seed[
            seed
        ] = noise

        noise_hashes[
            str(seed)
        ] = noise_hash

    print(
        "teacher noise hashes: PASS"
    )

    instruction = (
        protocol[
            "task"
        ]["instruction"]
    )

    # Same raw observation + same noise
    # must reproduce exactly.
    reference_observation = (
        raw_observation(
            local,
            20,
        )
    )

    reference_noise = (
        noise_by_seed[
            SEEDS[0]
        ]
    )

    reference_a = infer_teacher(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        observation=reference_observation,
        noise=reference_noise,
        instruction=instruction,
    )

    reference_b = infer_teacher(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        device=device,
        observation=reference_observation,
        noise=reference_noise,
        instruction=instruction,
    )

    deterministic_diff = float(
        np.max(
            np.abs(
                reference_a
                - reference_b
            )
        )
    )

    print(
        "deterministic max diff:",
        deterministic_diff,
    )

    if (
        deterministic_diff
        != 0.0
    ):
        raise RuntimeError(
            "Teacher inference is not "
            "deterministic."
        )

    teacher_actions = np.empty(
        (
            60,
            4,
            50,
            6,
        ),
        dtype=np.float32,
    )

    print()
    print(
        "=== GENERATE 240 RAW-OBS "
        "TEACHER ACTION CHUNKS ==="
    )

    for sample_index in range(
        60
    ):
        observation = (
            raw_observation(
                local,
                sample_index,
            )
        )

        for (
            seed_index,
            seed,
        ) in enumerate(
            SEEDS
        ):
            teacher_actions[
                sample_index,
                seed_index,
            ] = infer_teacher(
                policy=policy,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                device=device,
                observation=observation,
                noise=noise_by_seed[
                    seed
                ],
                instruction=instruction,
            )

        print(
            f"[{sample_index + 1:02d}/60] "
            f"{str(local['position_ids'][sample_index]):6s} "
            f"x="
            f"{float(local['object_x_m'][sample_index]):.3f} "
            f"{str(local['variation_ids'][sample_index])} "
            "done"
        )

    # --------------------------------
    # Local Point-wise KD
    # --------------------------------

    pointwise_target = (
        np.mean(
            teacher_actions.astype(
                np.float64
            ),
            axis=1,
        )
        .astype(
            np.float32
        )
    )

    # --------------------------------
    # Same-noise local Teacher response
    #
    # index 0:20   = .255
    # index 20:40  = .260
    # index 40:60  = .265
    # --------------------------------

    response_m005_by_seed = (
        teacher_actions[
            0:20
        ]
        - teacher_actions[
            20:40
        ]
    ).astype(
        np.float32
    )

    response_p005_by_seed = (
        teacher_actions[
            40:60
        ]
        - teacher_actions[
            20:40
        ]
    ).astype(
        np.float32
    )

    mean_response_m005 = (
        np.mean(
            response_m005_by_seed.astype(
                np.float64
            ),
            axis=1,
        )
        .astype(
            np.float32
        )
    )

    mean_response_p005 = (
        np.mean(
            response_p005_by_seed.astype(
                np.float64
            ),
            axis=1,
        )
        .astype(
            np.float32
        )
    )

    # --------------------------------
    # Local Response KD
    # --------------------------------

    response_target = (
        matched.copy()
    )

    for i in range(20):
        anchor_demo = matched[
            20 + i
        ]

        response_target[
            i
        ] = (
            anchor_demo
            + mean_response_m005[
                i
            ]
        ).astype(
            np.float32
        )

        response_target[
            20 + i
        ] = anchor_demo

        response_target[
            40 + i
        ] = (
            anchor_demo
            + mean_response_p005[
                i
            ]
        ).astype(
            np.float32
        )

    if not np.isfinite(
        teacher_actions
    ).all():
        raise RuntimeError(
            "Non-finite teacher actions."
        )

    if not np.isfinite(
        pointwise_target
    ).all():
        raise RuntimeError(
            "Non-finite point-wise target."
        )

    if not np.isfinite(
        response_target
    ).all():
        raise RuntimeError(
            "Non-finite response target."
        )

    # Anchor Response target must
    # exactly equal the demo target.
    if not np.array_equal(
        response_target[
            20:40
        ],
        matched[
            20:40
        ],
    ):
        raise RuntimeError(
            "Anchor Response target "
            "is not exactly demo."
        )

    max_formula_diff = 0.0

    for i in range(20):
        neg = float(
            np.max(
                np.abs(
                    (
                        response_target[
                            i
                        ]
                        - matched[
                            20 + i
                        ]
                    )
                    - mean_response_m005[
                        i
                    ]
                )
            )
        )

        pos = float(
            np.max(
                np.abs(
                    (
                        response_target[
                            40 + i
                        ]
                        - matched[
                            20 + i
                        ]
                    )
                    - mean_response_p005[
                        i
                    ]
                )
            )
        )

        max_formula_diff = max(
            max_formula_diff,
            neg,
            pos,
        )

    if (
        max_formula_diff
        > 1e-6
    ):
        raise RuntimeError(
            "Response target formula "
            "validation failed."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    combined = {
        key: local[key]
        for key in local.files
    }

    combined[
        "target_local_pointwise_kd"
    ] = pointwise_target

    combined[
        "target_local_response_kd"
    ] = response_target

    np.savez_compressed(
        COMBINED_PATH,
        **combined,
    )

    np.savez_compressed(
        TEACHER_PATH,

        teacher_noise_seeds=
            np.asarray(
                SEEDS,
                dtype=np.int64,
            ),

        teacher_actions_by_seed=
            teacher_actions,

        teacher_response_m005_by_seed=
            response_m005_by_seed,

        teacher_response_p005_by_seed=
            response_p005_by_seed,

        mean_teacher_response_m005=
            mean_response_m005,

        mean_teacher_response_p005=
            mean_response_p005,

        target_local_pointwise_kd=
            pointwise_target,

        target_local_response_kd=
            response_target,
    )

    rows = []

    for sample_index in range(
        60
    ):
        local_i = (
            sample_index
            % 20
        )

        position_id = str(
            local[
                "position_ids"
            ][sample_index]
        )

        anchor_demo = matched[
            20 + local_i
        ]

        if (
            position_id
            == "x_m005"
        ):
            response_by_seed = (
                response_m005_by_seed[
                    local_i
                ]
            )

            mean_response = (
                mean_response_m005[
                    local_i
                ]
            )

        elif (
            position_id
            == "anchor"
        ):
            response_by_seed = (
                np.zeros(
                    (4, 50, 6),
                    dtype=np.float32,
                )
            )

            mean_response = (
                np.zeros(
                    (50, 6),
                    dtype=np.float32,
                )
            )

        elif (
            position_id
            == "x_p005"
        ):
            response_by_seed = (
                response_p005_by_seed[
                    local_i
                ]
            )

            mean_response = (
                mean_response_p005[
                    local_i
                ]
            )

        else:
            raise RuntimeError(
                f"Unexpected position: "
                f"{position_id}"
            )

        teacher_dispersion = rms(
            teacher_actions[
                sample_index
            ]
            - pointwise_target[
                sample_index
            ][None]
        )

        response_dispersion = rms(
            response_by_seed
            - mean_response[
                None
            ]
        )

        rows.append({
            "sample_index":
                sample_index,

            "position_id":
                position_id,

            "object_x_m":
                f"{float(local['object_x_m'][sample_index]):.3f}",

            "variation_id":
                str(
                    local[
                        "variation_ids"
                    ][sample_index]
                ),

            "pointwise_target_rms":
                rms(
                    pointwise_target[
                        sample_index
                    ]
                ),

            "teacher_seed_dispersion_rms":
                teacher_dispersion,

            "pointwise_vs_anchor_demo_rms":
                rms(
                    pointwise_target[
                        sample_index
                    ]
                    - anchor_demo
                ),

            "mean_teacher_response_rms":
                rms(
                    mean_response
                ),

            "response_seed_dispersion_rms":
                response_dispersion,

            "response_vs_anchor_demo_rms":
                rms(
                    response_target[
                        sample_index
                    ]
                    - anchor_demo
                ),

            "response_target_min":
                float(
                    np.min(
                        response_target[
                            sample_index
                        ]
                    )
                ),

            "response_target_max":
                float(
                    np.max(
                        response_target[
                            sample_index
                        ]
                    )
                ),
        })

    with SUMMARY_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    source_paths = [
        PROTOCOL_PATH,
        LOCAL_PATH,
        OLD_METADATA_PATH,
    ]

    SOURCE_INPUTS_PATH.write_text(
        "\n".join(
            (
                f"{sha256_file(path)}  "
                f"{path.relative_to(ROOT)}"
            )
            for path
            in source_paths
        )
        + "\n",
        encoding="utf-8",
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
            "precision_place_response_kd_v1_targets",

        "source_git_commit":
            git_commit,

        "protocol_id":
            protocol[
                "experiment_id"
            ],

        "observation_image_source":
            (
                "direct MuJoCo no-MSAA "
                "uint8 renderer output"
            ),

        "source_dataset_images_are_video_encoded":
            True,

        "source_dataset_video_codec":
            "av1",

        "source_dataset_video_pix_fmt":
            "yuv420p",

        "raw_anchor_pixel_identity_with_video_decoded_dataset_required":
            False,

        "teacher_model":
            "pi05",

        "teacher_checkpoint":
            teacher_cfg[
                "teacher_checkpoint"
            ],

        "teacher_model_state_sha256":
            model_hash,

        "teacher_noise_seeds":
            SEEDS,

        "teacher_noise_sha256":
            noise_hashes,

        "same_noise_tensor_within_local_pair":
            True,

        "response_formula":
            (
                "A_T(x,epsilon) "
                "- A_T(0.260,epsilon)"
            ),

        "aggregation":
            (
                "same-noise response first; "
                "arithmetic mean across four "
                "Teacher seeds second"
            ),

        "aggregation_accumulator_dtype":
            "float64",

        "output_dtype":
            "float32",

        "action_space":
            teacher_cfg[
                "action_space"
            ],

        "action_clipping":
            "none",

        "sample_count":
            60,

        "teacher_action_count":
            240,

        "teacher_actions_shape":
            list(
                teacher_actions.shape
            ),

        "target_shape":
            list(
                response_target.shape
            ),

        "max_cross_x_state_diff":
            max_cross_x_state_diff,

        "max_matched_target_pair_diff":
            max_matched_pair_diff,

        "deterministic_check_max_abs_diff":
            deterministic_diff,

        "response_formula_max_abs_diff":
            max_formula_diff,

        "mean_response_m005_rms":
            rms(
                mean_response_m005
            ),

        "mean_response_p005_rms":
            rms(
                mean_response_p005
            ),

        "combined_training_data_sha256":
            sha256_file(
                COMBINED_PATH
            ),

        "teacher_output_sha256":
            sha256_file(
                TEACHER_PATH
            ),

        "target_summary_sha256":
            sha256_file(
                SUMMARY_PATH
            ),

        "source_inputs_sha256":
            sha256_file(
                SOURCE_INPUTS_PATH
            ),
    }

    METADATA_PATH.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== RESPONSE KD TARGET BUILD COMPLETE ==="
    )
    print(
        "teacher actions:",
        teacher_actions.shape,
    )
    print(
        "pointwise target:",
        pointwise_target.shape,
    )
    print(
        "response target:",
        response_target.shape,
    )
    print(
        "minus5 mean response RMS:",
        f"{rms(mean_response_m005):.6f}",
    )
    print(
        "plus5 mean response RMS:",
        f"{rms(mean_response_p005):.6f}",
    )
    print(
        "formula max diff:",
        f"{max_formula_diff:.3e}",
    )
    print(
        "saved:",
        COMBINED_PATH,
    )


if __name__ == "__main__":
    main()
