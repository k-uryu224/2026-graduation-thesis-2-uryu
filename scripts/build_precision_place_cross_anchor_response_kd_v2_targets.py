#!/usr/bin/env python3

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL = (
    ROOT
    / "configs/training/"
    "precision_place_cross_anchor_response_kd_v2_protocol.json"
)

SOURCE = (
    ROOT
    / "results/precision_place_kd_v1/"
    "training_data/training_samples.npz"
)

TEACHER = (
    ROOT
    / "results/precision_place_kd_v1/"
    "pointwise_kd_targets/"
    "teacher_actions_by_seed.npz"
)

OUTPUT_DIR = (
    ROOT
    / "results/"
    "precision_place_cross_anchor_response_kd_v2/"
    "targets"
)

COMBINED = (
    OUTPUT_DIR
    / "training_samples_with_cross_anchor_response_kd.npz"
)

RESPONSE_FILE = (
    OUTPUT_DIR
    / "cross_anchor_teacher_response.npz"
)

SUMMARY = (
    OUTPUT_DIR
    / "target_summary.csv"
)

METADATA = (
    OUTPUT_DIR
    / "metadata.json"
)

SOURCE_HASHES = (
    OUTPUT_DIR
    / "source_inputs.sha256"
)

ALPHAS = {
    "target_cross_response_alpha025":
        0.25,
    "target_cross_response_alpha050":
        0.50,
    "target_cross_response_alpha100":
        1.00,
}


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def rms(x):
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                x * x
            )
        )
    )


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    protocol = json.loads(
        PROTOCOL.read_text(
            encoding="utf-8"
        )
    )

    assert (
        protocol["experiment_id"]
        == "precision_place_cross_anchor_response_kd_v2"
    )

    with np.load(
        SOURCE,
        allow_pickle=False,
    ) as src:
        source = {
            key:
                np.asarray(src[key])
            for key in src.files
        }

    with np.load(
        TEACHER,
        allow_pickle=False,
    ) as td:
        teacher = {
            key:
                np.asarray(td[key])
            for key in td.files
        }

    required_source = {
        "object_x_m",
        "variation_ids",
        "source_episode_indices",
        "source_global_indices",
        "observation_state",
        "observation_images_top",
        "observation_images_wrist",
        "target_matched_control",
    }

    assert (
        set(source.keys())
        == required_source
    )

    xs = source[
        "object_x_m"
    ].astype(np.float64)

    variations = [
        str(x)
        for x in source[
            "variation_ids"
        ]
    ]

    expected_xs = np.asarray(
        [0.220] * 20
        + [0.240] * 20
        + [0.260] * 20,
        dtype=np.float64,
    )

    assert np.allclose(
        xs,
        expected_xs,
        atol=1e-6,
        rtol=0.0,
    )

    expected_variations = [
        f"v{i:02d}"
        for i in range(20)
    ]

    assert (
        variations[0:20]
        == expected_variations
    )

    assert (
        variations[20:40]
        == expected_variations
    )

    assert (
        variations[40:60]
        == expected_variations
    )

    state = source[
        "observation_state"
    ].astype(np.float64)

    max_state_diff = float(
        np.max(
            np.abs(
                state[20:40]
                - state[40:60]
            )
        )
    )

    assert max_state_diff <= 1e-12

    actions = teacher[
        "teacher_actions_by_seed"
    ].astype(np.float64)

    assert actions.shape == (
        60,
        4,
        50,
        6,
    )

    seeds = teacher[
        "teacher_noise_seeds"
    ].astype(np.int64)

    assert seeds.tolist() == [
        20261101,
        20261102,
        20261103,
        20261104,
    ]

    assert np.allclose(
        teacher[
            "object_x_m"
        ].astype(np.float64),
        xs,
        atol=1e-6,
        rtol=0.0,
    )

    assert [
        str(x)
        for x in teacher[
            "variation_ids"
        ]
    ] == variations

    demo = source[
        "target_matched_control"
    ].astype(np.float32)

    demo240 = (
        demo[20:40]
        .astype(np.float64)
    )

    demo260 = (
        demo[40:60]
        .astype(np.float64)
    )

    response_by_seed = (
        actions[40:60]
        - actions[20:40]
    )

    mean_teacher_response = np.mean(
        response_by_seed,
        axis=1,
        dtype=np.float64,
    )

    demo_response = (
        demo260
        - demo240
    )

    correction = (
        mean_teacher_response
        - demo_response
    )

    targets = {
        "target_matched_control":
            demo.copy(),
    }

    for key, alpha in ALPHAS.items():
        target = demo.copy()

        target260 = (
            demo260
            + alpha * correction
        ).astype(np.float32)

        target[40:60] = (
            target260
        )

        assert np.array_equal(
            target[0:40],
            demo[0:40],
        )

        expected260 = (
            demo260
            + alpha * correction
        )

        max_formula_diff = float(
            np.max(
                np.abs(
                    target[40:60]
                    .astype(np.float64)
                    - expected260
                )
            )
        )

        assert (
            max_formula_diff
            <= 1e-6
        )

        assert np.isfinite(
            target
        ).all()

        targets[key] = target

    np.savez_compressed(
        COMBINED,
        object_x_m=
            source[
                "object_x_m"
            ],
        variation_ids=
            source[
                "variation_ids"
            ],
        source_episode_indices=
            source[
                "source_episode_indices"
            ],
        source_global_indices=
            source[
                "source_global_indices"
            ],
        observation_state=
            source[
                "observation_state"
            ],
        observation_images_top=
            source[
                "observation_images_top"
            ],
        observation_images_wrist=
            source[
                "observation_images_wrist"
            ],
        target_matched_control=
            targets[
                "target_matched_control"
            ],
        target_cross_response_alpha025=
            targets[
                "target_cross_response_alpha025"
            ],
        target_cross_response_alpha050=
            targets[
                "target_cross_response_alpha050"
            ],
        target_cross_response_alpha100=
            targets[
                "target_cross_response_alpha100"
            ],
    )

    np.savez_compressed(
        RESPONSE_FILE,
        teacher_noise_seeds=
            seeds,
        teacher_response_by_seed=
            response_by_seed.astype(
                np.float32
            ),
        mean_teacher_response=
            mean_teacher_response.astype(
                np.float32
            ),
        demo_response=
            demo_response.astype(
                np.float32
            ),
        teacher_minus_demo_response=
            correction.astype(
                np.float32
            ),
    )

    rows = []

    for i in range(20):
        row = {
            "variation_id":
                expected_variations[i],
            "teacher_response_rms":
                rms(
                    mean_teacher_response[i]
                ),
            "demo_response_rms":
                rms(
                    demo_response[i]
                ),
            "teacher_minus_demo_response_rms":
                rms(
                    correction[i]
                ),
        }

        for key, alpha in ALPHAS.items():
            row[
                f"alpha_{alpha:.2f}_target_vs_demo260_rms"
            ] = rms(
                targets[key][40 + i]
                .astype(np.float64)
                - demo260[i]
            )

        rows.append(row)

    with SUMMARY.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "experiment_id":
            "precision_place_cross_anchor_response_kd_v2_targets",
        "source_training_data":
            str(
                SOURCE.relative_to(ROOT)
            ),
        "source_teacher_actions":
            str(
                TEACHER.relative_to(ROOT)
            ),
        "source_protocol":
            str(
                PROTOCOL.relative_to(ROOT)
            ),
        "reference_x_m":
            0.240,
        "target_x_m":
            0.260,
        "teacher_gate_x_m":
            [0.260],
        "alpha_candidates":
            list(
                ALPHAS.values()
            ),
        "teacher_noise_seeds":
            seeds.tolist(),
        "same_noise_difference_first":
            True,
        "target_clipping":
            "none",
        "max_reference_target_state_diff":
            max_state_diff,
        "aggregate_teacher_response_rms":
            rms(
                mean_teacher_response
            ),
        "aggregate_demo_response_rms":
            rms(
                demo_response
            ),
        "aggregate_teacher_minus_demo_response_rms":
            rms(
                correction
            ),
        "target_vs_demo260_rms": {
            key:
                rms(
                    targets[key][40:60]
                    .astype(np.float64)
                    - demo260
                )
            for key
            in ALPHAS
        },
    }

    METADATA.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    with SOURCE_HASHES.open(
        "w",
        encoding="utf-8",
    ) as f:
        for path in [
            PROTOCOL,
            SOURCE,
            TEACHER,
        ]:
            f.write(
                f"{sha256_file(path)}  "
                f"{path.relative_to(ROOT)}\n"
            )

    print(
        "max .240/.260 state diff:",
        max_state_diff,
    )

    print(
        "teacher response RMS:",
        f"{rms(mean_teacher_response):.6f}",
    )

    print(
        "demo response RMS:",
        f"{rms(demo_response):.6f}",
    )

    print(
        "teacher-demo correction RMS:",
        f"{rms(correction):.6f}",
    )

    for key, alpha in ALPHAS.items():
        print(
            f"alpha={alpha:.2f} "
            f"target-vs-demo260 RMS="
            f"{rms(targets[key][40:60].astype(np.float64)-demo260):.6f}"
        )

    print("saved:", COMBINED)
    print("CROSS-ANCHOR RESPONSE KD V2 TARGETS: PASS")


if __name__ == "__main__":
    main()
