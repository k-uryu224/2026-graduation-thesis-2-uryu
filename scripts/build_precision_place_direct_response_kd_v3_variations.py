#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEV = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_direct_response_kd_v3_dev.json"
)

FINAL = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_direct_response_kd_v3_final.json"
)


def lhs(
    *,
    seed,
    count,
    dimensions,
):
    rng = np.random.default_rng(
        seed
    )

    x = np.empty(
        (
            count,
            dimensions,
        ),
        dtype=np.float64,
    )

    for dim in range(
        dimensions
    ):
        permutation = (
            rng.permutation(
                count
            )
        )

        jitter = (
            rng.random(
                count
            )
        )

        x[:, dim] = (
            permutation
            + jitter
        ) / count

    return x


def build(
    *,
    output,
    seed,
    count,
    prefix,
    fixture_id,
    purpose,
):
    if output.exists():
        raise RuntimeError(
            f"Already exists: {output}"
        )

    unit = lhs(
        seed=seed,
        count=count,
        dimensions=6,
    )

    variations = []

    for i in range(
        count
    ):
        joints = (
            -2.0
            + 4.0
            * unit[
                i,
                :5,
            ]
        )

        z = (
            -0.005
            + 0.010
            * unit[
                i,
                5,
            ]
        )

        variations.append({
            "id":
                f"{prefix}{i:02d}",

            "home_joint_offsets_deg":
                [
                    round(
                        float(value),
                        6,
                    )
                    for value
                    in joints
                ],

            "pregrasp_z_offset_m":
                round(
                    float(z),
                    9,
                ),
        })

    payload = {
        "id":
            fixture_id,

        "sampling": {
            "method":
                "latin_hypercube",

            "seed":
                seed,

            "count":
                count,

            "generator":
                "numpy_manual_randomized_lhs_v1",
        },

        "purpose":
            purpose,

        "pairing":
            (
                "The same variation IDs are reused "
                "for every evaluated policy and "
                "every object-x position."
            ),

        "joint_order": [
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_flex_joint",
            "wrist_flex_joint",
            "wrist_roll_joint",
        ],

        "ranges": {
            "home_joint_offset_deg": [
                -2.0,
                2.0,
            ],

            "pregrasp_z_offset_m": [
                -0.005,
                0.005,
            ],
        },

        "variations":
            variations,
    }

    assert [
        row["id"]
        for row
        in variations
    ] == [
        f"{prefix}{i:02d}"
        for i
        in range(count)
    ]

    for row in variations:
        assert len(
            row[
                "home_joint_offsets_deg"
            ]
        ) == 5

        assert all(
            -2.0
            <= value
            <= 2.0
            for value
            in row[
                "home_joint_offsets_deg"
            ]
        )

        assert (
            -0.005
            <= row[
                "pregrasp_z_offset_m"
            ]
            <= 0.005
        )

    output.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "saved:",
        output,
    )

    print(
        "seed:",
        seed,
    )

    print(
        "variations:",
        count,
    )


def main():
    build(
        output=DEV,
        seed=20270120,
        count=10,
        prefix="g",
        fixture_id=(
            "precision_place_"
            "direct_response_kd_v3_dev"
        ),
        purpose=(
            "Fresh development nuisance "
            "fixture generated before v3 "
            "candidate training."
        ),
    )

    build(
        output=FINAL,
        seed=20270130,
        count=20,
        prefix="h",
        fixture_id=(
            "precision_place_"
            "direct_response_kd_v3_final"
        ),
        purpose=(
            "Fresh final nuisance fixture "
            "generated before v3 candidate "
            "training and sealed until "
            "development selection."
        ),
    )


if __name__ == "__main__":
    main()
