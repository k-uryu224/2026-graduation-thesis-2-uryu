#!/usr/bin/env python3

import argparse
import csv
import json
from pathlib import Path


ROOT = Path(
    "results/x_local_kd_selective_retention_v2/"
    "independent_evaluation"
)

FORMAL = ROOT / "formal"
ANALYSIS = ROOT / "analysis"

PROTOCOL_PATH = Path(
    "configs/evaluation/"
    "x_local_kd_selective_retention_v2_independent_evaluation_protocol.json"
)

POLICIES = [
    "frozen_smolvla",
    "matched_control_15",
    "naive_pointwise_kd_15",
    "selective_kd_15",
    "selective_retention_v2_15",
    "pi05_reference",
]

POSITIONS = [
    0.220,
    0.225,
    0.230,
    0.235,
    0.240,
    0.245,
    0.250,
    0.255,
    0.260,
]

POSITION_TYPES = {
    0.220: "train_anchor",
    0.225: "unseen_interpolation",
    0.230: "train_anchor",
    0.235: "unseen_interpolation",
    0.240: "train_anchor",
    0.245: "unseen_interpolation",
    0.250: "train_anchor",
    0.255: "unseen_interpolation",
    0.260: "train_anchor",
}

VARIATIONS = [
    f"ret{i:02d}"
    for i in range(10)
]

SEEDS = [
    20270321,
    20270322,
    20270323,
]

PROTECTION_POSITIONS = {
    0.255,
    0.260,
}

GATED_TRAIN_POSITIONS = {
    0.230,
    0.240,
}

UNGATED_TRAIN_POSITIONS = {
    0.220,
    0.250,
    0.260,
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--validate-only",
        action="store_true",
    )
    return p.parse_args()


def load_protocol():
    return json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )


def validate_design():
    protocol = load_protocol()

    assert protocol[
        "positions_m"
    ] == POSITIONS

    assert protocol[
        "policy_noise_seeds"
    ] == SEEDS

    assert protocol[
        "fresh_variations"
    ][
        "ids"
    ] == VARIATIONS

    assert protocol[
        "trials_per_policy"
    ] == 270

    assert protocol[
        "policy_count"
    ] == 6

    assert protocol[
        "total_formal_rollouts"
    ] == 1620

    assert protocol[
        "position_types"
    ][
        "teacher_disadvantage_protection_m"
    ] == [
        0.255,
        0.260,
    ]

    primary = protocol[
        "primary_outcomes"
    ]

    assert (
        primary[
            "overall_retention_effect"
        ][
            "comparison"
        ]
        ==
        "selective_retention_v2_15 - selective_kd_15"
    )

    assert (
        primary[
            "teacher_disadvantage_protection"
        ][
            "comparison"
        ]
        ==
        "selective_retention_v2_15 - selective_kd_15"
    )

    return protocol


def parse_success(value):
    s = str(value).strip().lower()

    if s in {
        "1",
        "1.0",
        "true",
        "yes",
    }:
        return 1

    if s in {
        "0",
        "0.0",
        "false",
        "no",
    }:
        return 0

    x = float(s)

    if x == 1.0:
        return 1

    if x == 0.0:
        return 0

    raise ValueError(
        f"Success is not binary: {value!r}"
    )


def position_key(value):
    return round(
        float(value),
        3,
    )


def expected_keys():
    return {
        (
            round(x, 3),
            variation,
            seed,
        )
        for x in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
    }


def load_policy(policy):
    path = (
        FORMAL
        / policy
        / "trial_summary.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(
            path
        )

    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    if len(rows) != 270:
        raise RuntimeError(
            f"{policy}: expected 270 rows, "
            f"got {len(rows)}"
        )

    mapping = {}

    for row in rows:
        required = {
            "object_x_m",
            "variation_id",
            "noise_seed",
            "success",
        }

        missing = required - set(row)

        if missing:
            raise RuntimeError(
                f"{policy}: missing fields "
                f"{sorted(missing)}"
            )

        key = (
            position_key(
                row[
                    "object_x_m"
                ]
            ),
            row[
                "variation_id"
            ],
            int(
                row[
                    "noise_seed"
                ]
            ),
        )

        if key in mapping:
            raise RuntimeError(
                f"{policy}: duplicate key "
                f"{key}"
            )

        mapping[key] = (
            parse_success(
                row[
                    "success"
                ]
            )
        )

    return mapping


def sum_positions(
    mapping,
    positions,
):
    wanted = {
        round(x, 3)
        for x in positions
    }

    return sum(
        success
        for (
            x,
            _variation,
            _seed,
        ), success
        in mapping.items()
        if x in wanted
    )


def bundle_rows(
    mappings,
):
    rows = []

    v1 = mappings[
        "selective_kd_15"
    ]

    v2 = mappings[
        "selective_retention_v2_15"
    ]

    for variation in VARIATIONS:
        for seed in SEEDS:
            v1_all = 0
            v2_all = 0

            v1_protection = 0
            v2_protection = 0

            for x in POSITIONS:
                key = (
                    round(x, 3),
                    variation,
                    seed,
                )

                s1 = v1[key]
                s2 = v2[key]

                v1_all += s1
                v2_all += s2

                if (
                    round(x, 3)
                    in PROTECTION_POSITIONS
                ):
                    v1_protection += s1
                    v2_protection += s2

            rows.append(
                {
                    "variation_id":
                        variation,
                    "noise_seed":
                        seed,
                    "selective_v1_overall_score":
                        v1_all,
                    "retention_v2_overall_score":
                        v2_all,
                    "overall_difference":
                        v2_all - v1_all,
                    "selective_v1_protection_score":
                        v1_protection,
                    "retention_v2_protection_score":
                        v2_protection,
                    "protection_difference":
                        v2_protection
                        - v1_protection,
                }
            )

    if len(rows) != 30:
        raise RuntimeError(
            "Expected 30 bundle rows."
        )

    return rows


def sign_summary(
    rows,
    key,
):
    values = [
        int(row[key])
        for row in rows
    ]

    return {
        "positive_bundles":
            sum(
                x > 0
                for x in values
            ),
        "tie_bundles":
            sum(
                x == 0
                for x in values
            ),
        "negative_bundles":
            sum(
                x < 0
                for x in values
            ),
        "sum_difference":
            sum(values),
        "mean_difference":
            sum(values)
            / len(values),
    }


def main():
    args = parse_args()

    protocol = validate_design()

    if args.validate_only:
        print(
            "SELECTIVE + RETENTION V2 "
            "ANALYZER DESIGN VALIDATION PASSED"
        )
        return

    if ANALYSIS.exists():
        raise RuntimeError(
            f"Analysis already exists: "
            f"{ANALYSIS}"
        )

    mappings = {
        policy:
            load_policy(
                policy
            )
        for policy in POLICIES
    }

    expected = expected_keys()

    if len(expected) != 270:
        raise RuntimeError(
            "Internal expected key count "
            "is not 270."
        )

    for policy, mapping in (
        mappings.items()
    ):
        keys = set(
            mapping
        )

        if keys != expected:
            missing = sorted(
                expected - keys
            )[:10]

            extra = sorted(
                keys - expected
            )[:10]

            raise RuntimeError(
                f"{policy}: paired-key "
                f"mismatch; missing="
                f"{missing}, extra={extra}"
            )

    position_rows = []

    for x in POSITIONS:
        key_x = round(
            x,
            3,
        )

        counts = {}

        for policy in POLICIES:
            counts[policy] = sum(
                success
                for (
                    row_x,
                    _variation,
                    _seed,
                ), success
                in mappings[
                    policy
                ].items()
                if row_x == key_x
            )

        position_rows.append(
            {
                "object_x_m":
                    x,
                "position_type":
                    POSITION_TYPES[
                        x
                    ],
                "frozen_successes":
                    counts[
                        "frozen_smolvla"
                    ],
                "matched_successes":
                    counts[
                        "matched_control_15"
                    ],
                "naive_kd_successes":
                    counts[
                        "naive_pointwise_kd_15"
                    ],
                "selective_v1_successes":
                    counts[
                        "selective_kd_15"
                    ],
                "retention_v2_successes":
                    counts[
                        "selective_retention_v2_15"
                    ],
                "pi05_successes":
                    counts[
                        "pi05_reference"
                    ],
                "retention_v2_vs_selective_v1_count":
                    counts[
                        "selective_retention_v2_15"
                    ]
                    - counts[
                        "selective_kd_15"
                    ],
                "retention_v2_vs_matched_count":
                    counts[
                        "selective_retention_v2_15"
                    ]
                    - counts[
                        "matched_control_15"
                    ],
                "retention_v2_vs_naive_count":
                    counts[
                        "selective_retention_v2_15"
                    ]
                    - counts[
                        "naive_pointwise_kd_15"
                    ],
                "retention_v2_vs_frozen_count":
                    counts[
                        "selective_retention_v2_15"
                    ]
                    - counts[
                        "frozen_smolvla"
                    ],
                "teacher_advantage_count":
                    counts[
                        "pi05_reference"
                    ]
                    - counts[
                        "frozen_smolvla"
                    ],
            }
        )

    totals = {
        policy:
            sum(
                mapping.values()
            )
        for policy, mapping
        in mappings.items()
    }

    v1_total = totals[
        "selective_kd_15"
    ]

    v2_total = totals[
        "selective_retention_v2_15"
    ]

    protection_v1 = (
        sum_positions(
            mappings[
                "selective_kd_15"
            ],
            PROTECTION_POSITIONS,
        )
    )

    protection_v2 = (
        sum_positions(
            mappings[
                "selective_retention_v2_15"
            ],
            PROTECTION_POSITIONS,
        )
    )

    gated_counts = {
        policy:
            sum_positions(
                mappings[
                    policy
                ],
                GATED_TRAIN_POSITIONS,
            )
        for policy in POLICIES
    }

    ungated_counts = {
        policy:
            sum_positions(
                mappings[
                    policy
                ],
                UNGATED_TRAIN_POSITIONS,
            )
        for policy in POLICIES
    }

    bundles = bundle_rows(
        mappings
    )

    paired_overall = (
        sign_summary(
            bundles,
            "overall_difference",
        )
    )

    paired_protection = (
        sign_summary(
            bundles,
            "protection_difference",
        )
    )

    summary = {
        "experiment_id":
            protocol[
                "experiment_id"
            ],
        "stage":
            "fresh_selective_retention_v2_confirmation",
        "total_formal_rollouts":
            1620,
        "trials_per_policy":
            270,
        "overall_success_counts":
            totals,
        "primary_outcomes": {
            "overall_retention_effect": {
                "selective_v1_successes":
                    v1_total,
                "retention_v2_successes":
                    v2_total,
                "difference_count":
                    v2_total
                    - v1_total,
                "difference_rate_points":
                    (
                        v2_total
                        - v1_total
                    )
                    / 270
                    * 100.0,
                "directional_hypothesis":
                    "selective_retention_v2_15 > selective_kd_15",
                "direction_observed":
                    v2_total
                    > v1_total,
            },
            "teacher_disadvantage_protection": {
                "positions_m": [
                    0.255,
                    0.260,
                ],
                "selective_v1_successes":
                    protection_v1,
                "retention_v2_successes":
                    protection_v2,
                "difference_count":
                    protection_v2
                    - protection_v1,
                "difference_rate_points":
                    (
                        protection_v2
                        - protection_v1
                    )
                    / 60
                    * 100.0,
                "directional_hypothesis":
                    "selective_retention_v2_15 > selective_kd_15",
                "direction_observed":
                    protection_v2
                    > protection_v1,
            },
        },
        "secondary_outcomes": {
            "overall_retention_v2_vs_matched_count":
                v2_total
                - totals[
                    "matched_control_15"
                ],
            "overall_retention_v2_vs_naive_count":
                v2_total
                - totals[
                    "naive_pointwise_kd_15"
                ],
            "overall_retention_v2_vs_frozen_count":
                v2_total
                - totals[
                    "frozen_smolvla"
                ],
            "gated_training_anchor_positions_m": [
                0.230,
                0.240,
            ],
            "gated_anchor_success_counts":
                gated_counts,
            "ungated_training_anchor_positions_m": [
                0.220,
                0.250,
                0.260,
            ],
            "ungated_anchor_success_counts":
                ungated_counts,
            "paired_bundle_overall":
                paired_overall,
            "paired_bundle_protection":
                paired_protection,
        },
        "interpretation_limit":
            (
                "Selective+Retention v2 was designed "
                "after the earlier capability-map and "
                "Selective-v1 results. This confirmation "
                "uses fresh ret00-ret09 trajectory "
                "variations and fresh policy-noise seeds. "
                "Directional outcomes are descriptive; "
                "no separately calibrated significance "
                "test was preregistered."
            ),
    }

    ANALYSIS.mkdir(
        parents=True,
        exist_ok=False,
    )

    position_path = (
        ANALYSIS
        / "position_summary.csv"
    )

    with position_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                position_rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            position_rows
        )

    bundle_path = (
        ANALYSIS
        / "paired_bundle_comparisons.csv"
    )

    with bundle_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                bundles[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            bundles
        )

    summary_path = (
        ANALYSIS
        / "evaluation_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "=== SELECTIVE + RETENTION V2 "
        "INDEPENDENT EVALUATION ==="
    )

    for row in position_rows:
        print(
            f"x={row['object_x_m']:.3f} "
            f"F={row['frozen_successes']:2d}/30 "
            f"M={row['matched_successes']:2d}/30 "
            f"N={row['naive_kd_successes']:2d}/30 "
            f"S1={row['selective_v1_successes']:2d}/30 "
            f"S2={row['retention_v2_successes']:2d}/30 "
            f"PI={row['pi05_successes']:2d}/30 "
            f"S2-S1="
            f"{row['retention_v2_vs_selective_v1_count']:+d}"
        )

    print()
    print(
        "OVERALL: "
        f"S2={v2_total}/270 "
        f"S1={v1_total}/270 "
        f"delta="
        f"{v2_total - v1_total:+d}"
    )

    print(
        "PROTECTION (.255,.260): "
        f"S2={protection_v2}/60 "
        f"S1={protection_v1}/60 "
        f"delta="
        f"{protection_v2 - protection_v1:+d}"
    )

    print()
    print(
        "paired overall:",
        paired_overall,
    )

    print(
        "paired protection:",
        paired_protection,
    )

    print()
    print(
        "SELECTIVE + RETENTION V2 "
        "INDEPENDENT ANALYSIS PASSED"
    )


if __name__ == "__main__":
    main()
