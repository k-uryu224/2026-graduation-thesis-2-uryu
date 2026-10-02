#!/usr/bin/env python3

import csv
import json
import math
from pathlib import Path


PROTOCOL_PATH = Path(
    "configs/evaluation/"
    "x_local_kd_capability_map_v1_protocol.json"
)

ROOT = Path(
    "results/"
    "x_local_kd_capability_map_v1"
)

FORMAL = ROOT / "formal"
ANALYSIS = ROOT / "analysis"

POLICIES = [
    "frozen_smolvla",
    "matched_control_15",
    "naive_pointwise_kd_15",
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

VARIATIONS = [
    f"cm{i:02d}"
    for i in range(10)
]

SEEDS = [
    20270121,
    20270122,
    20270123,
]

TRIALS_PER_POSITION = 30
TRIALS_PER_POLICY = 270


def parse_success(value):
    text = str(value).strip().lower()

    if text in {
        "1",
        "1.0",
        "true",
        "yes",
    }:
        return True

    if text in {
        "0",
        "0.0",
        "false",
        "no",
    }:
        return False

    raise ValueError(
        f"Unsupported success value: {value!r}"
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


def read_trials(policy):
    path = (
        FORMAL
        / policy
        / "trial_summary.csv"
    )

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    if len(rows) != TRIALS_PER_POLICY:
        raise RuntimeError(
            f"{policy}: expected "
            f"{TRIALS_PER_POLICY} rows, "
            f"got {len(rows)}"
        )

    parsed = {}

    for row in rows:
        key = (
            round(
                float(
                    row["object_x_m"]
                ),
                3,
            ),
            row["variation_id"],
            int(
                row["noise_seed"]
            ),
        )

        if key in parsed:
            raise RuntimeError(
                f"{policy}: duplicate trial {key}"
            )

        parsed[key] = parse_success(
            row["success"]
        )

    return parsed


def pearson(xs, ys):
    if len(xs) != len(ys):
        raise ValueError(
            "Length mismatch"
        )

    n = len(xs)

    if n < 2:
        return None

    mx = sum(xs) / n
    my = sum(ys) / n

    dx = [
        x - mx
        for x in xs
    ]

    dy = [
        y - my
        for y in ys
    ]

    numerator = sum(
        a * b
        for a, b in zip(dx, dy)
    )

    denominator_x = math.sqrt(
        sum(
            a * a
            for a in dx
        )
    )

    denominator_y = math.sqrt(
        sum(
            b * b
            for b in dy
        )
    )

    if (
        denominator_x == 0
        or denominator_y == 0
    ):
        return None

    return (
        numerator
        / (
            denominator_x
            * denominator_y
        )
    )


def average_ranks(values):
    indexed = sorted(
        enumerate(values),
        key=lambda item: item[1],
    )

    ranks = [
        0.0
        for _ in values
    ]

    i = 0

    while i < len(indexed):
        j = i + 1

        while (
            j < len(indexed)
            and indexed[j][1]
            == indexed[i][1]
        ):
            j += 1

        rank = (
            (i + 1) + j
        ) / 2.0

        for k in range(i, j):
            original_index = (
                indexed[k][0]
            )

            ranks[
                original_index
            ] = rank

        i = j

    return ranks


def spearman(xs, ys):
    return pearson(
        average_ranks(xs),
        average_ranks(ys),
    )


def sign(value):
    if value > 0:
        return 1

    if value < 0:
        return -1

    return 0


def paired_counts(
    trials,
    first_policy,
    second_policy,
    x,
):
    both_success = 0
    both_fail = 0
    first_only = 0
    second_only = 0

    for variation in VARIATIONS:
        for seed in SEEDS:
            key = (
                x,
                variation,
                seed,
            )

            first = trials[
                first_policy
            ][key]

            second = trials[
                second_policy
            ][key]

            if first and second:
                both_success += 1

            elif (
                not first
                and not second
            ):
                both_fail += 1

            elif first:
                first_only += 1

            else:
                second_only += 1

    return {
        "both_success":
            both_success,
        "both_fail":
            both_fail,
        "first_only_success":
            first_only,
        "second_only_success":
            second_only,
        "second_minus_first":
            second_only - first_only,
    }


def validate_protocol():
    protocol = json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    positions = [
        round(
            float(x),
            3,
        )
        for x in protocol[
            "positions_m"
        ]
    ]

    assert positions == [
        round(x, 3)
        for x in POSITIONS
    ]

    assert (
        protocol[
            "trajectory_variations"
        ]["ids"]
        == VARIATIONS
    )

    assert (
        protocol[
            "policy_noise_seeds"
        ]
        == SEEDS
    )

    assert (
        protocol[
            "rollout"
        ]["total_formal_rollouts"]
        == 1080
    )


def main():
    validate_protocol()

    trials = {
        policy: read_trials(policy)
        for policy in POLICIES
    }

    expected = expected_keys()

    if len(expected) != 270:
        raise RuntimeError(
            "Expected-key construction failed"
        )

    for policy in POLICIES:
        keys = set(
            trials[policy]
        )

        if keys != expected:
            missing = (
                expected - keys
            )

            extra = (
                keys - expected
            )

            raise RuntimeError(
                f"{policy}: key mismatch; "
                f"missing={len(missing)} "
                f"extra={len(extra)}"
            )

    summary_rows = []
    paired_rows = []

    teacher_advantages = []
    kd_target_effects = []

    for raw_x in POSITIONS:
        x = round(
            raw_x,
            3,
        )

        counts = {}

        for policy in POLICIES:
            values = [
                value
                for (
                    trial_x,
                    _variation,
                    _seed,
                ), value
                in trials[
                    policy
                ].items()
                if trial_x == x
            ]

            if (
                len(values)
                != TRIALS_PER_POSITION
            ):
                raise RuntimeError(
                    f"{policy} x={x}: "
                    f"expected 30 trials, "
                    f"got {len(values)}"
                )

            counts[policy] = sum(
                int(value)
                for value in values
            )

        teacher_advantage = (
            counts[
                "pi05_reference"
            ]
            - counts[
                "frozen_smolvla"
            ]
        )

        kd_target_effect = (
            counts[
                "naive_pointwise_kd_15"
            ]
            - counts[
                "matched_control_15"
            ]
        )

        kd_vs_frozen = (
            counts[
                "naive_pointwise_kd_15"
            ]
            - counts[
                "frozen_smolvla"
            ]
        )

        matched_vs_frozen = (
            counts[
                "matched_control_15"
            ]
            - counts[
                "frozen_smolvla"
            ]
        )

        teacher_vs_kd = (
            counts[
                "pi05_reference"
            ]
            - counts[
                "naive_pointwise_kd_15"
            ]
        )

        teacher_advantages.append(
            teacher_advantage
        )

        kd_target_effects.append(
            kd_target_effect
        )

        summary_rows.append({
            "object_x_m":
                f"{x:.3f}",
            "frozen_successes":
                counts[
                    "frozen_smolvla"
                ],
            "matched_successes":
                counts[
                    "matched_control_15"
                ],
            "kd_successes":
                counts[
                    "naive_pointwise_kd_15"
                ],
            "pi05_successes":
                counts[
                    "pi05_reference"
                ],
            "frozen_rate":
                counts[
                    "frozen_smolvla"
                ]
                / TRIALS_PER_POSITION,
            "matched_rate":
                counts[
                    "matched_control_15"
                ]
                / TRIALS_PER_POSITION,
            "kd_rate":
                counts[
                    "naive_pointwise_kd_15"
                ]
                / TRIALS_PER_POSITION,
            "pi05_rate":
                counts[
                    "pi05_reference"
                ]
                / TRIALS_PER_POSITION,
            "teacher_advantage_count":
                teacher_advantage,
            "kd_target_effect_count":
                kd_target_effect,
            "kd_vs_frozen_count":
                kd_vs_frozen,
            "matched_vs_frozen_count":
                matched_vs_frozen,
            "teacher_vs_kd_count":
                teacher_vs_kd,
        })

        kd_matched = paired_counts(
            trials,
            "matched_control_15",
            "naive_pointwise_kd_15",
            x,
        )

        teacher_student = paired_counts(
            trials,
            "frozen_smolvla",
            "pi05_reference",
            x,
        )

        paired_rows.append({
            "object_x_m":
                f"{x:.3f}",

            "kd_matched_both_success":
                kd_matched[
                    "both_success"
                ],
            "kd_matched_both_fail":
                kd_matched[
                    "both_fail"
                ],
            "matched_only_success":
                kd_matched[
                    "first_only_success"
                ],
            "kd_only_success":
                kd_matched[
                    "second_only_success"
                ],
            "paired_kd_minus_matched":
                kd_matched[
                    "second_minus_first"
                ],

            "teacher_student_both_success":
                teacher_student[
                    "both_success"
                ],
            "teacher_student_both_fail":
                teacher_student[
                    "both_fail"
                ],
            "student_only_success":
                teacher_student[
                    "first_only_success"
                ],
            "teacher_only_success":
                teacher_student[
                    "second_only_success"
                ],
            "paired_teacher_minus_student":
                teacher_student[
                    "second_minus_first"
                ],
        })

    spearman_r = spearman(
        teacher_advantages,
        kd_target_effects,
    )

    pearson_r = pearson(
        teacher_advantages,
        kd_target_effects,
    )

    signs = [
        (
            sign(a),
            sign(b),
        )
        for a, b in zip(
            teacher_advantages,
            kd_target_effects,
        )
    ]

    sign_agreement_count = sum(
        int(a == b)
        for a, b in signs
    )

    ANALYSIS.mkdir(
        parents=True,
        exist_ok=False,
    )

    summary_path = (
        ANALYSIS
        / "capability_map_summary.csv"
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    paired_path = (
        ANALYSIS
        / "paired_comparisons.csv"
    )

    with paired_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                paired_rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            paired_rows
        )

    association = {
        "experiment_id":
            "x_local_kd_capability_map_v1",

        "stage":
            "prospective_capability_mapping",

        "positions_m":
            POSITIONS,

        "trials_per_position_per_policy":
            TRIALS_PER_POSITION,

        "total_formal_rollouts":
            1080,

        "teacher_advantage_definition":
            (
                "pi05_reference_successes "
                "- frozen_smolvla_successes"
            ),

        "kd_target_effect_definition":
            (
                "naive_pointwise_kd_15_successes "
                "- matched_control_15_successes"
            ),

        "teacher_advantage_counts":
            teacher_advantages,

        "kd_target_effect_counts":
            kd_target_effects,

        "primary_association": {
            "metric":
                "spearman_rank_correlation",
            "value":
                spearman_r,
            "n_x_positions":
                9,
        },

        "secondary_association": {
            "pearson_correlation":
                pearson_r,
            "sign_agreement_count":
                sign_agreement_count,
            "sign_agreement_total":
                9,
            "sign_rule":
                (
                    "positive=1, negative=-1, "
                    "zero=0; zero agrees only "
                    "with zero"
                ),
        },

        "interpretation_limit":
            (
                "This is a prospectively frozen "
                "capability-map analysis. The "
                "association is descriptive and "
                "does not establish causality or "
                "constitute a pass/fail confirmation."
            ),
    }

    association_path = (
        ANALYSIS
        / "association_summary.json"
    )

    association_path.write_text(
        json.dumps(
            association,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "=== CAPABILITY MAP SUMMARY ==="
    )

    for row in summary_rows:
        print(
            "x={object_x_m} "
            "F={frozen_successes:2d}/30 "
            "M={matched_successes:2d}/30 "
            "KD={kd_successes:2d}/30 "
            "PI={pi05_successes:2d}/30 "
            "T_adv={teacher_advantage_count:+d} "
            "KD_effect={kd_target_effect_count:+d}"
            .format(**row)
        )

    print()
    print(
        "Spearman:",
        spearman_r,
    )

    print(
        "Pearson:",
        pearson_r,
    )

    print(
        "Sign agreement:",
        f"{sign_agreement_count}/9",
    )

    print()
    print(
        "CAPABILITY MAP ANALYSIS PASSED"
    )


if __name__ == "__main__":
    main()
