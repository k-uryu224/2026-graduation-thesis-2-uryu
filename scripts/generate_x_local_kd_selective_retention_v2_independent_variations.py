#!/usr/bin/env python3

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DEFAULT_PROTOCOL = (
    ROOT
    / "configs/evaluation/"
      "x_local_kd_selective_retention_v2_independent_evaluation_protocol.json"
)


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--protocol",
        type=Path,
        default=DEFAULT_PROTOCOL,
    )

    p.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    return p.parse_args()


def load_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def fingerprint(variation):
    return tuple(
        [
            float(
                variation[
                    "pregrasp_z_offset_m"
                ]
            ).hex()
        ]
        + [
            float(x).hex()
            for x in variation[
                "home_joint_offsets_deg"
            ]
        ]
    )


def existing_fingerprints(
    output_path,
):
    found = {}

    for path in sorted(
        (
            ROOT
            / "configs/trajectory"
        ).glob("*.json")
    ):
        if (
            path.resolve()
            == output_path.resolve()
        ):
            continue

        try:
            data = load_json(path)
        except Exception:
            continue

        variations = data.get(
            "variations",
            []
        )

        if not isinstance(
            variations,
            list,
        ):
            continue

        for variation in variations:
            if not isinstance(
                variation,
                dict,
            ):
                continue

            if (
                "pregrasp_z_offset_m"
                not in variation
                or
                "home_joint_offsets_deg"
                not in variation
            ):
                continue

            try:
                fp = fingerprint(
                    variation
                )
            except Exception:
                continue

            found.setdefault(
                fp,
                [],
            ).append(
                (
                    str(
                        path.relative_to(
                            ROOT
                        )
                    ),
                    variation.get(
                        "id",
                        "<unknown>",
                    ),
                )
            )

    return found


def main():
    args = parse_args()

    protocol_path = (
        args.protocol
        if args.protocol.is_absolute()
        else ROOT / args.protocol
    )

    output_path = (
        args.output
        if args.output.is_absolute()
        else ROOT / args.output
    )

    if output_path.exists():
        raise RuntimeError(
            f"Output already exists: "
            f"{output_path}"
        )

    protocol = load_json(
        protocol_path
    )

    cfg = protocol[
        "fresh_variations"
    ]

    ids = list(
        cfg[
            "ids"
        ]
    )

    expected_ids = [
        f"ret{i:02d}"
        for i in range(10)
    ]

    if ids != expected_ids:
        raise RuntimeError(
            f"Unexpected IDs: {ids}"
        )

    seed = int(
        cfg[
            "generation_seed"
        ]
    )

    if seed != 20270301:
        raise RuntimeError(
            "Unexpected generation seed."
        )

    if (
        cfg[
            "numpy_bit_generator"
        ]
        != "PCG64"
    ):
        raise RuntimeError(
            "Expected PCG64."
        )

    if int(
        cfg[
            "count"
        ]
    ) != 10:
        raise RuntimeError(
            "Expected count=10."
        )

    if bool(
        cfg[
            "resampling"
        ]
    ):
        raise RuntimeError(
            "Resampling must be false."
        )

    rng = np.random.Generator(
        np.random.PCG64(
            seed
        )
    )

    variations = []

    # Frozen draw order:
    #   1. pregrasp z offset
    #   2. five home-joint offsets
    # repeated exactly once per variation.
    for variation_id in ids:
        pregrasp_z = float(
            rng.uniform(
                -0.005,
                0.005,
            )
        )

        home_offsets = [
            float(x)
            for x in rng.uniform(
                -2.0,
                2.0,
                size=5,
            )
        ]

        variations.append(
            {
                "id":
                    variation_id,
                "home_joint_offsets_deg":
                    home_offsets,
                "pregrasp_z_offset_m":
                    pregrasp_z,
            }
        )

    if len(variations) != 10:
        raise RuntimeError(
            "Expected exactly "
            "10 variations."
        )

    old = existing_fingerprints(
        output_path
    )

    for variation in variations:
        fp = fingerprint(
            variation
        )

        if fp in old:
            raise RuntimeError(
                "Exact variation fingerprint "
                f"collision for "
                f"{variation['id']}: "
                f"{old[fp]}"
            )

    fixture = {
        "id":
            "grasp_variations_x_local_kd_selective_retention_v2_independent_eval",
        "sampling": {
            "method":
                "independent_uniform",
            "seed":
                seed,
            "numpy_bit_generator":
                "PCG64",
            "count":
                10,
            "resampling":
                False,
            "draw_order_per_variation": [
                "pregrasp_z_offset_m",
                "five_home_joint_offsets_deg",
            ],
        },
        "pairing":
            "The same ret00-ret09 variation IDs are reused at all nine object-x positions and all three policy-noise seeds.",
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

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            fixture,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "WROTE:",
        output_path.relative_to(
            ROOT
        ),
    )

    for variation in variations:
        print(
            variation[
                "id"
            ],
            "pre_z=",
            f"{variation['pregrasp_z_offset_m']:+.9f}",
            "home=",
            " ".join(
                f"{x:+.6f}"
                for x in variation[
                    "home_joint_offsets_deg"
                ]
            ),
        )

    print(
        "EXACT FINGERPRINT OVERLAP "
        "WITH EXISTING FIXTURES: 0"
    )


if __name__ == "__main__":
    main()
