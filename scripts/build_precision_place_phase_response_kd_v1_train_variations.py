#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = (
    ROOT
    / "configs/trajectory/"
      "precision_place_variations_phase_response_kd_v1_train.json"
)

SEED = 20270310
COUNT = 20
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
                "id": f"p{i:02d}",
                "home_joint_offsets_deg": [
                    round(float(x), 6)
                    for x in home[i]
                ],
            }
        )

    payload = {
        "id":
            "precision_place_variations_phase_response_kd_v1_train",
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
        "purpose":
            "Fresh nuisance fixture for Phase-Response KD v1 training-target generation.",
        "pairing":
            "The same p00-p19 variation defines the x=0.240/x=0.260 t3 observation pair.",
        "active_factors_only":
            True,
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
            ]
        },
        "variations":
            variations,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            payload,
            indent=2,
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
