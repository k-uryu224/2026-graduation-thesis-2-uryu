#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_response_kd_confirm_v1.json"
)

SEED = 20261120
COUNT = 20
DIM = 6


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    rng = np.random.default_rng(SEED)

    # Standard randomized Latin-hypercube construction.
    unit = np.empty(
        (COUNT, DIM),
        dtype=np.float64,
    )

    for dim in range(DIM):
        strata = (
            np.arange(
                COUNT,
                dtype=np.float64,
            )
            + rng.random(COUNT)
        ) / COUNT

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

    for i in range(COUNT):
        variations.append({
            "id": f"d{i:02d}",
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
        "id":
            "precision_place_variations_response_kd_confirm_v1",
        "sampling": {
            "method":
                "latin_hypercube",
            "seed":
                SEED,
            "count":
                COUNT,
            "generator":
                "numpy_manual_randomized_lhs_v1",
        },
        "purpose":
            "Independent confirmatory nuisance fixture generated before Response-KD target generation, student training, or Response-KD rollout evaluation.",
        "pairing":
            "The same confirmatory variation IDs are reused for every evaluated policy and every object-x position.",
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
                2.0
            ],
            "pregrasp_z_offset_m": [
                -0.005,
                0.005
            ]
        },
        "variations":
            variations,
    }

    # Safety checks.
    assert len(variations) == 20
    assert [
        v["id"]
        for v in variations
    ] == [
        f"d{i:02d}"
        for i in range(20)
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
            <= v["pregrasp_z_offset_m"]
            <= 0.005
        )

    OUTPUT.write_text(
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
        OUTPUT,
    )
    print(
        "seed:",
        SEED,
    )
    print(
        "variations:",
        len(variations),
    )


if __name__ == "__main__":
    main()
