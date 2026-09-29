#!/usr/bin/env python3

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "x_local_kd_screening_v1_protocol.json"
)

FORMAL_ROOT = (
    ROOT
    / "results/x_local_kd_screening_v1/"
    "retention_screen/formal"
)

ANALYSIS_ROOT = (
    ROOT
    / "results/x_local_kd_screening_v1/"
    "retention_screen/analysis"
)

POLICIES = {
    "frozen_base": None,
    "matched_025": 25,
    "matched_050": 50,
    "matched_100": 100,
}


def parse_success(value):
    x = str(value).strip().lower()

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
        f"Unknown success value: {value!r}"
    )


def key_for(row):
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
    protocol = json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    r = protocol[
        "retention_screen"
    ]

    positions = [
        round(float(x), 6)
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

    if len(expected_keys) != 50:
        raise RuntimeError(
            "Expected exactly 50 trial keys."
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
                f"Missing: {path}"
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
                f"{policy}: "
                f"expected 50 rows, "
                f"got {len(rows)}"
            )

        policy_data = {}

        for row in rows:
            key = key_for(
                row
            )

            if key not in expected_keys:
                raise RuntimeError(
                    f"{policy}: "
                    f"unexpected key {key}"
                )

            if key in policy_data:
                raise RuntimeError(
                    f"{policy}: "
                    f"duplicate key {key}"
                )

            if abs(
                float(
                    row["object_y_m"]
                )
            ) > 1e-12:
                raise RuntimeError(
                    f"{policy}: "
                    f"unexpected object_y"
                )

            policy_data[key] = (
                parse_success(
                    row["success"]
                )
            )

            if all(
                c in row
                for c in state_cols
            ):
                states[
                    (policy, key)
                ] = tuple(
                    float(
                        row[c]
                    )
                    for c in state_cols
                )

        if (
            set(
                policy_data.keys()
            )
            != expected_keys
        ):
            raise RuntimeError(
                f"{policy}: key set mismatch"
            )

        data[policy] = (
            policy_data
        )

    if states:
        expected_state_count = (
            len(POLICIES)
            * len(expected_keys)
        )

        if (
            len(states)
            != expected_state_count
        ):
            raise RuntimeError(
                "Initial-state columns are "
                "inconsistently present."
            )

        max_state_diff = 0.0

        for key in expected_keys:
            ref = states[
                (
                    "frozen_base",
                    key,
                )
            ]

            for policy in POLICIES:
                current = states[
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
                        current,
                    )
                )

                max_state_diff = max(
                    max_state_diff,
                    diff,
                )

                if diff > 1e-12:
                    raise RuntimeError(
                        "Initial-state mismatch: "
                        f"{policy} {key} "
                        f"{diff}"
                    )
    else:
        max_state_diff = None

    def count_success(
        policy,
        position=None,
    ):
        total = 0

        for key, success in (
            data[
                policy
            ].items()
        ):
            x = key[0]

            if (
                position is not None
                and x != position
            ):
                continue

            total += int(
                success
            )

        return total

    base_total = (
        count_success(
            "frozen_base"
        )
    )

    base_by_x = {
        x:
            count_success(
                "frozen_base",
                x,
            )
        for x in positions
    }

    analysis_rows = []

    passed_steps = []

    for policy, step in (
        POLICIES.items()
    ):
        total = (
            count_success(
                policy
            )
        )

        by_x = {
            x:
                count_success(
                    policy,
                    x,
                )
            for x in positions
        }

        if policy == (
            "frozen_base"
        ):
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
                    else int(step)
                ),
            "total_success":
                total,
            "base_total_success":
                base_total,
            "total_delta_vs_base":
                total - base_total,
            "total_guard_pass":
                int(total_guard),
            "per_position_guard_pass":
                int(position_guard),
            "retention_pass":
                int(passed),
        }

        for x in positions:
            tag = (
                f"x_{int(round(x * 1000)):03d}"
            )

            row[
                f"{tag}_success"
            ] = by_x[x]

            row[
                f"{tag}_base_success"
            ] = base_by_x[x]

            row[
                f"{tag}_delta"
            ] = (
                by_x[x]
                - base_by_x[x]
            )

        analysis_rows.append(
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
        "selected"
        if selected_step is not None
        else "none_pass_stop_before_naive_kd"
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
                analysis_rows[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            analysis_rows
        )

    paired_path = (
        ANALYSIS_ROOT
        / "paired_trials.csv"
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
            "x_local_kd_screening_v1",
        "stage":
            "matched_control_retention_screen",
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
                "candidate >= base - 2 successes over 50 paired trials",
            "per_position":
                "candidate >= base - 1 success at every position over 10 paired trials",
            "choose":
                "largest passing step"
        },
        "initial_state_pairing_checked":
            bool(states),
        "max_initial_state_diff":
            max_state_diff,
        "local_screening_positions_used":
            False,
        "pi05_used":
            False,
    }

    selection_path = (
        ANALYSIS_ROOT
        / "selection.json"
    )

    selection_path.write_text(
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
        "=== RETENTION SUMMARY ==="
    )

    for row in analysis_rows:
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
            "DECISION: STOP BEFORE NAIVE KD"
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
