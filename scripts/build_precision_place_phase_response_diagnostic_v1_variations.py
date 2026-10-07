#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_phase_response_diagnostic_v1.json"
)

SEED = 20270210
COUNT = 10
DIM = 5


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    rng = np.random.default_rng(SEED)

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

    home = -2.0 + 4.0 * unit

    variations = []

    for i in range(COUNT):
        variations.append(
            {
                "id": f"m{i:02d}",
                "home_joint_offsets_deg": [
                    round(float(x), 6)
                    for x in home[i]
                ],
            }
        )

    expected_ids = [
        f"m{i:02d}"
        for i in range(COUNT)
    ]

    assert [
        v["id"]
        for v in variations
    ] == expected_ids

    for variation in variations:
        values = (
            variation[
                "home_joint_offsets_deg"
            ]
        )

        assert len(values) == 5

        assert all(
            -2.0 <= x <= 2.0
            for x in values
        )

    payload = {
        "id":
            "precision_place_variations_phase_response_diagnostic_v1",
        "sampling": {
            "method":
                "latin_hypercube",
            "seed":
                SEED,
            "count":
                COUNT,
            "dimension":
                DIM,
            "generator":
                "numpy_manual_randomized_lhs_v1",
        },
        "purpose": (
            "Fresh nuisance fixture for the "
            "pre-contact phase-response diagnostic. "
            "Generated before diagnostic outcomes."
        ),
        "pairing": (
            "The same m00-m09 variations are used "
            "for all source rollout seeds and both models."
        ),
        "active_factors_only": True,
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
        },
        "variations":
            variations,
    }

    OUTPUT.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print("saved:", OUTPUT)
    print("seed:", SEED)
    print(
        "variation ids:",
        variations[0]["id"],
        "...",
        variations[-1]["id"],
    )


if __name__ == "__main__":
    main()
