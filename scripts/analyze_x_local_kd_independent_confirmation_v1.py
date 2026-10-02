#!/usr/bin/env python3

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FORMAL = (
    ROOT
    / "results/x_local_kd_independent_confirmation_v1/"
    "formal"
)

ANALYSIS = (
    ROOT
    / "results/x_local_kd_independent_confirmation_v1/"
    "analysis"
)

POLICIES = [
    "frozen_smolvla",
    "matched_control_15",
    "naive_pointwise_kd_15",
    "pi05_reference",
]

POSITIONS = [
    0.235,
    0.240,
    0.245,
]

VARIATIONS = [
    f"ic{i:02d}"
    for i in range(10)
]

SEEDS = [
    20261221,
    20261222,
    20261223,
]


def parse_success(value):
    x = str(
        value
    ).strip().lower()

    if x in {
        "1",
        "true",
        "yes",
    }:
        return 1

    if x in {
        "0",
        "false",
        "no",
    }:
        return 0

    raise RuntimeError(
        f"Unknown success value: "
        f"{value!r}"
    )


def key_from_row(row):
    return (
        round(
            float(
                row["object_x_m"]
            ),
            6,
        ),
        row["variation_id"],
        int(
            row["noise_seed"]
        ),
    )


def main():
    expected = {
        (
            round(x, 6),
            variation,
            seed,
        )
        for x in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
    }

    if len(expected) != 90:
        raise RuntimeError(
            "Expected exactly 90 keys."
        )

    data = {}
    states = {}

    state_cols = [
        f"initial_state_{i}"
        for i in range(6)
    ]

    for policy in POLICIES:
        path = (
            FORMAL
            / policy
            / "trial_summary.csv"
        )

        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}"
            )

        with path.open(
            newline="",
            encoding="utf-8",
        ) as f:
            rows = list(
                csv.DictReader(f)
            )

        if len(rows) != 90:
            raise RuntimeError(
                f"{policy}: "
                f"expected 90 rows, "
                f"got {len(rows)}"
            )

        current = {}

        for row in rows:
            key = key_from_row(
                row
            )

            if key not in expected:
                raise RuntimeError(
                    f"{policy}: "
                    f"unexpected key {key}"
                )

            if key in current:
                raise RuntimeError(
                    f"{policy}: "
                    f"duplicate key {key}"
                )

            if (
                "object_y_m"
                in row
                and abs(
                    float(
                        row["object_y_m"]
                    )
                ) > 1e-12
            ):
                raise RuntimeError(
                    f"{policy}: "
                    "object_y != 0"
                )

            current[key] = (
                parse_success(
                    row["success"]
                )
            )

            if all(
                col in row
                for col in state_cols
            ):
                states[
                    (
                        policy,
                        key,
                    )
                ] = tuple(
                    float(
                        row[col]
                    )
                    for col
                    in state_cols
                )

        if set(current) != expected:
            raise RuntimeError(
                f"{policy}: "
                "paired key mismatch"
            )

        data[policy] = current

    #
    # Initial-state consistency is required
    # among the three SmolVLA policies.
    #
    smol_policies = [
        "frozen_smolvla",
        "matched_control_15",
        "naive_pointwise_kd_15",
    ]

    max_smol_state_diff = None

    if states:
        max_smol_state_diff = 0.0

        for key in expected:
            ref = states[
                (
                    "frozen_smolvla",
                    key,
                )
            ]

            for policy in smol_policies:
                state = states[
                    (
                        policy,
                        key,
                    )
                ]

                diff = max(
                    abs(a - b)
                    for a, b
                    in zip(
                        ref,
                        state,
                    )
                )

                max_smol_state_diff = max(
                    max_smol_state_diff,
                    diff,
                )

                if diff > 1e-12:
                    raise RuntimeError(
                        "SmolVLA initial state "
                        "pairing mismatch: "
                        f"{policy} {key} "
                        f"{diff}"
                    )

    def successes(
        policy,
        x,
    ):
        xr = round(
            x,
            6,
        )

        return sum(
            success
            for key, success
            in data[policy].items()
            if key[0] == xr
        )

    summary_rows = []

    for policy in POLICIES:
        total = sum(
            data[
                policy
            ].values()
        )

        for x in POSITIONS:
            n_success = successes(
                policy,
                x,
            )

            summary_rows.append(
                {
                    "policy":
                        policy,
                    "object_x_m":
                        f"{x:.3f}",
                    "successes":
                        n_success,
                    "trials":
                        30,
                    "success_rate":
                        n_success / 30.0,
                    "total_success_90":
                        total,
                }
            )

    paired_rows = []

    for key in sorted(
        expected
    ):
        x, variation, seed = key

        paired_rows.append(
            {
                "object_x_m":
                    f"{x:.3f}",
                "variation_id":
                    variation,
                "noise_seed":
                    seed,
                **{
                    f"{policy}_success":
                        data[
                            policy
                        ][key]
                    for policy
                    in POLICIES
                },
            }
        )

    kd = (
        "naive_pointwise_kd_15"
    )

    def paired_comparison(
        x,
        comparator,
    ):
        xr = round(
            x,
            6,
        )

        keys = [
            key
            for key in expected
            if key[0] == xr
        ]

        kd_success = sum(
            data[kd][key]
            for key in keys
        )

        comparator_success = sum(
            data[
                comparator
            ][key]
            for key in keys
        )

        kd_only = sum(
            1
            for key in keys
            if (
                data[kd][key] == 1
                and data[
                    comparator
                ][key] == 0
            )
        )

        comparator_only = sum(
            1
            for key in keys
            if (
                data[kd][key] == 0
                and data[
                    comparator
                ][key] == 1
            )
        )

        both_success = sum(
            1
            for key in keys
            if (
                data[kd][key] == 1
                and data[
                    comparator
                ][key] == 1
            )
        )

        both_fail = sum(
            1
            for key in keys
            if (
                data[kd][key] == 0
                and data[
                    comparator
                ][key] == 0
            )
        )

        return {
            "kd_success":
                kd_success,
            "comparator_success":
                comparator_success,
            "paired_success_delta":
                (
                    kd_success
                    - comparator_success
                ),
            "kd_only_success":
                kd_only,
            "comparator_only_success":
                comparator_only,
            "both_success":
                both_success,
            "both_fail":
                both_fail,
        }

    x235_frozen = (
        paired_comparison(
            0.235,
            "frozen_smolvla",
        )
    )

    x235_matched = (
        paired_comparison(
            0.235,
            "matched_control_15",
        )
    )

    x245_frozen = (
        paired_comparison(
            0.245,
            "frozen_smolvla",
        )
    )

    x245_matched = (
        paired_comparison(
            0.245,
            "matched_control_15",
        )
    )

    conditions = {
        "x_0235_kd_vs_frozen_ge_plus3":
            (
                x235_frozen[
                    "paired_success_delta"
                ]
                >= 3
            ),
        "x_0235_kd_vs_matched_ge_plus3":
            (
                x235_matched[
                    "paired_success_delta"
                ]
                >= 3
            ),
        "x_0245_kd_vs_frozen_le_minus3":
            (
                x245_frozen[
                    "paired_success_delta"
                ]
                <= -3
            ),
        "x_0245_kd_vs_matched_le_minus3":
            (
                x245_matched[
                    "paired_success_delta"
                ]
                <= -3
            ),
    }

    supported = all(
        conditions.values()
    )

    signal = {
        "experiment_id":
            "x_local_kd_independent_confirmation_v1",
        "stage":
            "independent_confirmation",
        "trials_per_position_per_policy":
            30,
        "positions_m":
            POSITIONS,
        "comparison_x_0235": {
            "kd_vs_frozen":
                x235_frozen,
            "kd_vs_matched":
                x235_matched,
        },
        "comparison_x_0245": {
            "kd_vs_frozen":
                x245_frozen,
            "kd_vs_matched":
                x245_matched,
        },
        "conditions":
            conditions,
        "all_four_conditions":
            supported,
        "status":
            (
                "asymmetric_transfer_independently_confirmed"
                if supported
                else
                "independent_confirmation_not_supported"
            ),
        "interpretation_limit":
            (
                "Independent confirmation using fresh "
                "trajectory variations and fresh "
                "policy noise seeds. The tested x "
                "positions remain the previously "
                "identified locations."
            ),
        "max_smolvla_initial_state_diff":
            max_smol_state_diff,
        "pi05_reference_successes": {
            f"{x:.3f}":
                successes(
                    "pi05_reference",
                    x,
                )
            for x in POSITIONS
        },
    }

    ANALYSIS.mkdir(
        parents=True,
        exist_ok=False,
    )

    with (
        ANALYSIS
        / "screening_summary.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                summary_rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    with (
        ANALYSIS
        / "paired_trials.csv"
    ).open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                paired_rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            paired_rows
        )

    (
        ANALYSIS
        / "screening_signal.json"
    ).write_text(
        json.dumps(
            signal,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== INDEPENDENT CONFIRMATION SUMMARY ==="
    )

    for x in POSITIONS:
        print()
        print(
            f"x={x:.3f}"
        )

        for policy in POLICIES:
            n = successes(
                policy,
                x,
            )

            print(
                f"  {policy:24s} "
                f"{n:2d}/30"
            )

    print()
    print(
        "=== PRE-SPECIFIED CONFIRMATION RULE ==="
    )

    for name, value in (
        conditions.items()
    ):
        print(
            f"{name}: "
            f"{'PASS' if value else 'FAIL'}"
        )

    print()

    print(
        "all_four_conditions:",
        supported,
    )

    print(
        "status:",
        signal["status"],
    )


if __name__ == "__main__":
    main()
