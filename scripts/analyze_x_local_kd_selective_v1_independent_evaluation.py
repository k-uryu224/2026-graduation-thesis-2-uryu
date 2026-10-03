#!/usr/bin/env python3

import csv
import json
import math
from collections import defaultdict
from pathlib import Path


ROOT = Path(
    "results/x_local_kd_selective_v1/"
    "independent_evaluation"
)

FORMAL = ROOT / "formal"
ANALYSIS = ROOT / "analysis"

POLICIES = [
    "frozen_smolvla",
    "matched_control_15",
    "naive_pointwise_kd_15",
    "selective_kd_15",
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
    f"sel{i:02d}"
    for i in range(10)
]

SEEDS = [
    20270221,
    20270222,
    20270223,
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

    try:
        x = float(s)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported success value: {value!r}"
        ) from exc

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

        x = position_key(
            row["object_x_m"]
        )

        variation = row[
            "variation_id"
        ]

        seed = int(
            row[
                "noise_seed"
            ]
        )

        key = (
            x,
            variation,
            seed,
        )

        if key in mapping:
            raise RuntimeError(
                f"{policy}: duplicate key {key}"
            )

        mapping[key] = parse_success(
            row[
                "success"
            ]
        )

    return mapping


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
            _seed
        ), success
        in mapping.items()
        if x in wanted
    )


def policy_total(mapping):
    return sum(
        mapping.values()
    )


def bundle_rows(
    mappings,
):
    rows = []

    selective = mappings[
        "selective_kd_15"
    ]

    naive = mappings[
        "naive_pointwise_kd_15"
    ]

    for variation in VARIATIONS:
        for seed in SEEDS:
            overall_sel = 0
            overall_naive = 0

            protection_sel = 0
            protection_naive = 0

            for x in POSITIONS:
                key = (
                    round(x, 3),
                    variation,
                    seed,
                )

                s = selective[key]
                n = naive[key]

                overall_sel += s
                overall_naive += n

                if (
                    round(x, 3)
                    in PROTECTION_POSITIONS
                ):
                    protection_sel += s
                    protection_naive += n

            rows.append(
                {
                    "variation_id":
                        variation,

                    "noise_seed":
                        seed,

                    "selective_overall_score":
                        overall_sel,

                    "naive_overall_score":
                        overall_naive,

                    "overall_difference":
                        overall_sel
                        - overall_naive,

                    "selective_protection_score":
                        protection_sel,

                    "naive_protection_score":
                        protection_naive,

                    "protection_difference":
                        protection_sel
                        - protection_naive,
                }
            )

    if len(rows) != 30:
        raise RuntimeError(
            f"Expected 30 bundle rows, "
            f"got {len(rows)}"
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
    if ANALYSIS.exists():
        raise RuntimeError(
            f"Analysis already exists: "
            f"{ANALYSIS}"
        )

    mappings = {
        policy:
            load_policy(policy)
        for policy in POLICIES
    }

    expected = expected_keys()

    if len(expected) != 270:
        raise RuntimeError(
            "Internal expected-key count "
            "is not 270"
        )

    for policy, mapping in mappings.items():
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
                f"{policy}: paired-key mismatch; "
                f"missing={missing}, "
                f"extra={extra}"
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
                    _seed
                ), success
                in mappings[
                    policy
                ].items()
                if row_x == key_x
            )

        row = {
            "object_x_m":
                f"{x:.3f}",

            "position_type":
                POSITION_TYPES[
                    key_x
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

            "selective_kd_successes":
                counts[
                    "selective_kd_15"
                ],

            "pi05_successes":
                counts[
                    "pi05_reference"
                ],
        }

        row.update(
            {
                "frozen_rate":
                    row[
                        "frozen_successes"
                    ]
                    / 30.0,

                "matched_rate":
                    row[
                        "matched_successes"
                    ]
                    / 30.0,

                "naive_kd_rate":
                    row[
                        "naive_kd_successes"
                    ]
                    / 30.0,

                "selective_kd_rate":
                    row[
                        "selective_kd_successes"
                    ]
                    / 30.0,

                "pi05_rate":
                    row[
                        "pi05_successes"
                    ]
                    / 30.0,

                "selective_vs_naive_count":
                    row[
                        "selective_kd_successes"
                    ]
                    - row[
                        "naive_kd_successes"
                    ],

                "selective_vs_matched_count":
                    row[
                        "selective_kd_successes"
                    ]
                    - row[
                        "matched_successes"
                    ],

                "naive_vs_matched_count":
                    row[
                        "naive_kd_successes"
                    ]
                    - row[
                        "matched_successes"
                    ],

                "teacher_advantage_count":
                    row[
                        "pi05_successes"
                    ]
                    - row[
                        "frozen_successes"
                    ],
            }
        )

        position_rows.append(
            row
        )

    overall = {
        policy:
            policy_total(
                mappings[
                    policy
                ]
            )
        for policy in POLICIES
    }

    protection = {
        policy:
            sum_positions(
                mappings[
                    policy
                ],
                PROTECTION_POSITIONS,
            )
        for policy in POLICIES
    }

    gated = {
        policy:
            sum_positions(
                mappings[
                    policy
                ],
                GATED_TRAIN_POSITIONS,
            )
        for policy in POLICIES
    }

    ungated = {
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

    overall_delta = (
        overall[
            "selective_kd_15"
        ]
        - overall[
            "naive_pointwise_kd_15"
        ]
    )

    protection_delta = (
        protection[
            "selective_kd_15"
        ]
        - protection[
            "naive_pointwise_kd_15"
        ]
    )

    summary = {
        "experiment_id":
            "x_local_kd_selective_v1_independent_evaluation",

        "stage":
            "fresh_selective_kd_confirmation",

        "total_formal_rollouts":
            1350,

        "trials_per_policy":
            270,

        "overall_success_counts":
            overall,

        "primary_outcomes": {
            "overall_selective_vs_naive": {
                "selective_successes":
                    overall[
                        "selective_kd_15"
                    ],

                "naive_successes":
                    overall[
                        "naive_pointwise_kd_15"
                    ],

                "difference_count":
                    overall_delta,

                "difference_rate_points":
                    100.0
                    * overall_delta
                    / 270.0,

                "directional_hypothesis":
                    "selective > naive",

                "direction_observed":
                    overall_delta > 0,
            },

            "teacher_disadvantage_protection": {
                "positions_m": [
                    0.255,
                    0.260,
                ],

                "selective_successes":
                    protection[
                        "selective_kd_15"
                    ],

                "naive_successes":
                    protection[
                        "naive_pointwise_kd_15"
                    ],

                "difference_count":
                    protection_delta,

                "difference_rate_points":
                    100.0
                    * protection_delta
                    / 60.0,

                "directional_hypothesis":
                    "selective > naive",

                "direction_observed":
                    protection_delta > 0,
            },
        },

        "secondary_outcomes": {
            "overall_selective_vs_matched_count":
                overall[
                    "selective_kd_15"
                ]
                - overall[
                    "matched_control_15"
                ],

            "gated_training_anchor_positions_m":
                [
                    0.230,
                    0.240,
                ],

            "gated_anchor_success_counts":
                gated,

            "gated_selective_vs_matched_count":
                gated[
                    "selective_kd_15"
                ]
                - gated[
                    "matched_control_15"
                ],

            "gated_selective_vs_naive_count":
                gated[
                    "selective_kd_15"
                ]
                - gated[
                    "naive_pointwise_kd_15"
                ],

            "ungated_training_anchor_positions_m":
                [
                    0.220,
                    0.250,
                    0.260,
                ],

            "ungated_anchor_success_counts":
                ungated,

            "ungated_selective_vs_matched_count":
                ungated[
                    "selective_kd_15"
                ]
                - ungated[
                    "matched_control_15"
                ],

            "ungated_selective_vs_naive_count":
                ungated[
                    "selective_kd_15"
                ]
                - ungated[
                    "naive_pointwise_kd_15"
                ],

            "paired_bundle_overall":
                sign_summary(
                    bundles,
                    "overall_difference",
                ),

            "paired_bundle_protection":
                sign_summary(
                    bundles,
                    "protection_difference",
                ),
        },

        "interpretation_limit":
            (
                "The gate was designed using the earlier "
                "capability map. This evaluation uses fresh "
                "trajectory variations and policy-noise seeds. "
                "Directional outcomes are descriptive and are "
                "not a separately calibrated significance test."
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
                position_rows[0]
            ),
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
                bundles[0]
            ),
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
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "=== SELECTIVE KD V1 INDEPENDENT EVALUATION ==="
    )

    for row in position_rows:
        print(
            "x={object_x_m} "
            "F={frozen_successes:2d}/30 "
            "M={matched_successes:2d}/30 "
            "N={naive_kd_successes:2d}/30 "
            "S={selective_kd_successes:2d}/30 "
            "PI={pi05_successes:2d}/30 "
            "S-N={selective_vs_naive_count:+d} "
            "S-M={selective_vs_matched_count:+d}"
            .format(
                **row
            )
        )

    print()
    print(
        "OVERALL:",
        f"S={overall['selective_kd_15']}/270",
        f"N={overall['naive_pointwise_kd_15']}/270",
        f"delta={overall_delta:+d}",
    )

    print(
        "PROTECTION (.255,.260):",
        f"S={protection['selective_kd_15']}/60",
        f"N={protection['naive_pointwise_kd_15']}/60",
        f"delta={protection_delta:+d}",
    )

    print()
    print(
        "paired overall:",
        summary[
            "secondary_outcomes"
        ][
            "paired_bundle_overall"
        ],
    )

    print(
        "paired protection:",
        summary[
            "secondary_outcomes"
        ][
            "paired_bundle_protection"
        ],
    )

    print()
    print(
        "SELECTIVE KD V1 INDEPENDENT ANALYSIS PASSED"
    )


if __name__ == "__main__":
    main()
