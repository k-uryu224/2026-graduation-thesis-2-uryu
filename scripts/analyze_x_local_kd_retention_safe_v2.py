#!/usr/bin/env python3

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "x_local_kd_retention_safe_v2_protocol.json"
)

FORMAL_ROOT = (
    ROOT
    / "results/x_local_kd_retention_safe_v2/"
    "retention/formal"
)

ANALYSIS_ROOT = (
    ROOT
    / "results/x_local_kd_retention_safe_v2/"
    "retention/analysis"
)

POLICIES = {
    "frozen_base": None,
    "matched_005": 5,
    "matched_010": 10,
    "matched_015": 15,
}


def parse_success(value):
    x = str(
        value
    ).strip().lower()

    if x in {
        "1",
        "true",
        "yes",
    }:
        return True

    if x in {
        "0",
        "false",
        "no",
    }:
        return False

    raise RuntimeError(
        f"Unknown success value: "
        f"{value!r}"
    )


def trial_key(row):
    return (
        round(
            float(
                row[
                    "object_x_m"
                ]
            ),
            6,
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


def main():
    protocol = json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    r = protocol[
        "retention_screen"
    ]

    positions = [
        round(
            float(x),
            6,
        )
        for x in r[
            "positions_m"
        ]
    ]

    variations = list(
        r[
            "variation_ids"
        ]
    )

    seeds = [
        int(x)
        for x in r[
            "noise_seeds"
        ]
    ]

    expected_keys = {
        (
            x,
            variation,
            seed,
        )
        for x in positions
        for variation in variations
        for seed in seeds
    }

    if len(
        expected_keys
    ) != 50:
        raise RuntimeError(
            "Expected 50 paired trials."
        )

    data = {}
    states = {}

    state_cols = [
        f"initial_state_{i}"
        for i in range(6)
    ]

    for policy in POLICIES:
        path = (
            FORMAL_ROOT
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

        if len(rows) != 50:
            raise RuntimeError(
                f"{policy}: expected 50, "
                f"got {len(rows)}"
            )

        current = {}

        for row in rows:
            key = trial_key(
                row
            )

            if key not in expected_keys:
                raise RuntimeError(
                    f"{policy}: "
                    f"unexpected trial {key}"
                )

            if key in current:
                raise RuntimeError(
                    f"{policy}: "
                    f"duplicate {key}"
                )

            if abs(
                float(
                    row[
                        "object_y_m"
                    ]
                )
            ) > 1e-12:
                raise RuntimeError(
                    f"{policy}: "
                    "object_y mismatch"
                )

            current[key] = (
                parse_success(
                    row[
                        "success"
                    ]
                )
            )

            if all(
                column in row
                for column in state_cols
            ):
                states[
                    (
                        policy,
                        key,
                    )
                ] = tuple(
                    float(
                        row[column]
                    )
                    for column
                    in state_cols
                )

        if set(
            current
        ) != expected_keys:
            raise RuntimeError(
                f"{policy}: "
                "trial-key mismatch"
            )

        data[
            policy
        ] = current

    max_state_diff = None

    if states:
        expected_state_count = (
            len(POLICIES)
            * len(
                expected_keys
            )
        )

        if len(
            states
        ) != expected_state_count:
            raise RuntimeError(
                "Inconsistent initial-state "
                "columns."
            )

        max_state_diff = 0.0

        for key in (
            expected_keys
        ):
            ref = states[
                (
                    "frozen_base",
                    key,
                )
            ]

            for policy in POLICIES:
                state = states[
                    (
                        policy,
                        key,
                    )
                ]

                diff = max(
                    abs(
                        a - b
                    )
                    for a, b
                    in zip(
                        ref,
                        state,
                    )
                )

                max_state_diff = max(
                    max_state_diff,
                    diff,
                )

                if diff > 1e-12:
                    raise RuntimeError(
                        "Initial state mismatch: "
                        f"{policy} {key} "
                        f"{diff}"
                    )

    def successes(
        policy,
        position=None,
    ):
        return sum(
            int(success)
            for key, success
            in data[
                policy
            ].items()
            if (
                position is None
                or key[0]
                == position
            )
        )

    base_total = (
        successes(
            "frozen_base"
        )
    )

    base_by_x = {
        x:
            successes(
                "frozen_base",
                x,
            )
        for x in positions
    }

    rows = []
    passed_steps = []

    for policy, step in (
        POLICIES.items()
    ):
        total = (
            successes(
                policy
            )
        )

        by_x = {
            x:
                successes(
                    policy,
                    x,
                )
            for x in positions
        }

        if step is None:
            total_guard = True
            position_guard = True
            passed = True
        else:
            total_guard = (
                total
                >= base_total - 2
            )

            position_guard = all(
                by_x[x]
                >= base_by_x[x] - 1
                for x in positions
            )

            passed = (
                total_guard
                and position_guard
            )

            if passed:
                passed_steps.append(
                    int(step)
                )

        row = {
            "policy":
                policy,
            "step":
                (
                    ""
                    if step is None
                    else step
                ),
            "total_success":
                total,
            "base_total_success":
                base_total,
            "total_delta_vs_base":
                total - base_total,
            "total_guard_pass":
                int(
                    total_guard
                ),
            "per_position_guard_pass":
                int(
                    position_guard
                ),
            "retention_pass":
                int(
                    passed
                ),
        }

        for x in positions:
            mm = int(
                round(
                    x * 1000
                )
            )

            row[
                f"x_{mm:03d}_success"
            ] = by_x[x]

            row[
                f"x_{mm:03d}_base_success"
            ] = base_by_x[x]

            row[
                f"x_{mm:03d}_delta"
            ] = (
                by_x[x]
                - base_by_x[x]
            )

        rows.append(
            row
        )

    selected_step = (
        max(
            passed_steps
        )
        if passed_steps
        else None
    )

    status = (
        "retention_budget_fixed"
        if selected_step
        is not None
        else
        "none_pass"
    )

    ANALYSIS_ROOT.mkdir(
        parents=True,
        exist_ok=False,
    )

    summary_path = (
        ANALYSIS_ROOT
        / "retention_summary.csv"
    )

    with summary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            rows
        )

    paired_rows = []

    for key in sorted(
        expected_keys
    ):
        x, variation, seed = key

        row = {
            "object_x_m":
                f"{x:.3f}",
            "variation_id":
                variation,
            "noise_seed":
                seed,
        }

        for policy in POLICIES:
            row[
                f"{policy}_success"
            ] = int(
                data[
                    policy
                ][key]
            )

        paired_rows.append(
            row
        )

    paired_path = (
        ANALYSIS_ROOT
        / "paired_trials.csv"
    )

    with paired_path.open(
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

    selection = {
        "experiment_id":
            "x_local_kd_retention_safe_v2",
        "teacher_used":
            False,
        "base_total_success":
            base_total,
        "base_success_by_position":
            {
                f"{x:.3f}":
                    base_by_x[x]
                for x in positions
            },
        "passed_candidate_steps":
            sorted(
                passed_steps
            ),
        "selected_step":
            selected_step,
        "status":
            status,
        "selection_rule": {
            "total":
                "candidate >= base - 2 over 50 paired trials",
            "per_position":
                "candidate >= base - 1 at every x over 10 paired trials",
            "choose":
                "largest passing step",
        },
        "new_noise_seeds":
            seeds,
        "initial_state_pairing_checked":
            bool(
                states
            ),
        "max_initial_state_diff":
            max_state_diff,
        "x_0235_used":
            False,
        "x_0245_used":
            False,
        "pi05_used":
            False,
    }

    (
        ANALYSIS_ROOT
        / "selection.json"
    ).write_text(
        json.dumps(
            selection,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== RETENTION-SAFE V2 ==="
    )

    for row in rows:
        print(
            f"{row['policy']:12s} "
            f"{row['total_success']:2d}/50 "
            f"delta="
            f"{row['total_delta_vs_base']:+d} "
            f"pass="
            f"{row['retention_pass']}"
        )

    print()

    if selected_step is None:
        print(
            "SELECTED STEP: NONE"
        )
        print(
            "DECISION: V2 NO-GO"
        )
    else:
        print(
            "SELECTED STEP:",
            selected_step,
        )
        print(
            "DECISION: RETENTION BUDGET FIXED"
        )


if __name__ == "__main__":
    main()
