#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEV_OUTPUT = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_cross_anchor_response_kd_v2_dev.json"
)

FINAL_OUTPUT = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_cross_anchor_response_kd_v2_final.json"
)

DIM = 6


def build_fixture(
    output,
    fixture_id,
    prefix,
    seed,
    count,
    purpose,
):
    if output.exists():
        raise RuntimeError(
            f"Output already exists: {output}"
        )

    rng = np.random.default_rng(seed)

    unit = np.empty(
        (count, DIM),
        dtype=np.float64,
    )

    for dim in range(DIM):
        strata = (
            np.arange(
                count,
                dtype=np.float64,
            )
            + rng.random(count)
        ) / count

        rng.shuffle(strata)

        unit[:, dim] = strata

    home = (
        -2.0
        + 4.0 * unit[:, :5]
    )

    pregrasp = (
        -0.005
        + 0.010 * unit[:, 5]
    )

    variations = []

    for i in range(count):
        variations.append({
            "id": f"{prefix}{i:02d}",
            "home_joint_offsets_deg": [
                round(float(x), 6)
                for x in home[i]
            ],
            "pregrasp_z_offset_m":
                round(
                    float(pregrasp[i]),
                    9,
                ),
        })

    payload = {
        "id": fixture_id,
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
                "for every evaluated policy and every "
                "object-x position."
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

    assert len(variations) == count

    assert [
        v["id"]
        for v in variations
    ] == [
        f"{prefix}{i:02d}"
        for i in range(count)
    ]

    for v in variations:
        assert len(
            v["home_joint_offsets_deg"]
        ) == 5

        assert all(
            -2.0 <= x <= 2.0
            for x
            in v[
                "home_joint_offsets_deg"
            ]
        )

        assert (
            -0.005
            <= v[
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

    print("saved:", output)
    print("seed:", seed)
    print("variations:", count)


def main():
    build_fixture(
        output=DEV_OUTPUT,
        fixture_id=(
            "precision_place_variations_"
            "cross_anchor_response_kd_v2_dev"
        ),
        prefix="e",
        seed=20261201,
        count=10,
        purpose=(
            "Development fixture for alpha selection "
            "in Cross-Anchor Response KD v2."
        ),
    )

    build_fixture(
        output=FINAL_OUTPUT,
        fixture_id=(
            "precision_place_variations_"
            "cross_anchor_response_kd_v2_final"
        ),
        prefix="f",
        seed=20261210,
        count=20,
        purpose=(
            "Reserved independent final fixture for "
            "Cross-Anchor Response KD v2. This fixture "
            "must not be used for alpha selection."
        ),
    )


if __name__ == "__main__":
    main()
