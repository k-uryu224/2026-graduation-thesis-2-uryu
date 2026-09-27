#!/usr/bin/env python3

import argparse
import csv
import itertools
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

FORMAL_ROOT = (
    ROOT
    / "results"
    / "local_xy_variation_sensitivity_v1"
    / "formal"
)

DEFAULT_OUTPUT = (
    ROOT
    / "results"
    / "local_xy_variation_sensitivity_v1"
    / "analysis"
)

POSITIONS = [
    ("x_m005", 0.235, 0.000),
    ("x_p005", 0.245, 0.000),
    ("nominal", 0.240, 0.000),
    ("y_m005", 0.240, -0.005),
    ("y_p005", 0.240, 0.005),
]

MODELS = [
    "smolvla",
    "pi05",
]

EXPECTED_SEEDS = [
    32026091,
    32026092,
    32026093,
    32026094,
    32026095,
]

EXPECTED_VARIATIONS = [
    f"v{i:02d}"
    for i in range(20)
]

BLOCK_A = EXPECTED_VARIATIONS[:5]
BLOCK_B = EXPECTED_VARIATIONS[5:]

STATE_COLUMNS = [
    f"initial_state_{i}"
    for i in range(6)
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    return parser.parse_args()


def exact_mcnemar_two_sided(
    smolvla_only,
    pi05_only,
):
    n = smolvla_only + pi05_only

    if n == 0:
        return 1.0

    k = min(
        smolvla_only,
        pi05_only,
    )

    lower_tail = sum(
        math.comb(n, i)
        for i in range(k + 1)
    ) / (2 ** n)

    return min(
        1.0,
        2.0 * lower_tail,
    )


def holm_adjust(
    p_values,
):
    m = len(p_values)

    order = sorted(
        range(m),
        key=lambda i: p_values[i],
    )

    adjusted = [
        1.0
        for _ in p_values
    ]

    running_max = 0.0

    for rank, index in enumerate(order):
        value = min(
            1.0,
            (m - rank)
            * p_values[index],
        )

        running_max = max(
            running_max,
            value,
        )

        adjusted[index] = running_max

    return adjusted


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def read_json(path):
    return json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )


def validate_metadata(
    *,
    model,
    position,
    expected_x,
    expected_y,
    metadata,
):
    object_x = metadata.get(
        "object_x_m"
    )

    if (
        not isinstance(object_x, list)
        or len(object_x) != 1
        or abs(
            float(object_x[0])
            - expected_x
        ) > 1e-12
    ):
        raise RuntimeError(
            f"{model}/{position}: "
            "metadata object_x mismatch"
        )

    if abs(
        float(
            metadata[
                "object_y_m"
            ]
        )
        - expected_y
    ) > 1e-12:
        raise RuntimeError(
            f"{model}/{position}: "
            "metadata object_y mismatch"
        )

    if (
        metadata.get(
            "variation_ids"
        )
        != EXPECTED_VARIATIONS
    ):
        raise RuntimeError(
            f"{model}/{position}: "
            "variation list mismatch"
        )

    if (
        metadata.get(
            "noise_seeds"
        )
        != EXPECTED_SEEDS
    ):
        raise RuntimeError(
            f"{model}/{position}: "
            "noise seed list mismatch"
        )

    if int(
        metadata["frames"]
    ) != 210:
        raise RuntimeError(
            f"{model}/{position}: "
            "frames mismatch"
        )

    if abs(
        float(
            metadata[
                "success_minimum_lift_m"
            ]
        )
        - 0.07
    ) > 1e-12:
        raise RuntimeError(
            f"{model}/{position}: "
            "success threshold mismatch"
        )

    if abs(
        float(
            metadata[
                "success_hold_duration_s"
            ]
        )
        - 0.5
    ) > 1e-12:
        raise RuntimeError(
            f"{model}/{position}: "
            "hold duration mismatch"
        )

    if int(
        metadata[
            "execution_horizon"
        ]
    ) != 50:
        raise RuntimeError(
            f"{model}/{position}: "
            "execution horizon mismatch"
        )

    if int(
        metadata[
            "completed_trials"
        ]
    ) != 100:
        raise RuntimeError(
            f"{model}/{position}: "
            "metadata completed_trials mismatch"
        )


def load_position(
    *,
    model,
    position,
    expected_x,
    expected_y,
):
    directory = (
        FORMAL_ROOT
        / model
        / position
    )

    trial_path = (
        directory
        / "trial_summary.csv"
    )

    metadata_path = (
        directory
        / "metadata.json"
    )

    if not trial_path.is_file():
        raise RuntimeError(
            f"Missing: {trial_path}"
        )

    if not metadata_path.is_file():
        raise RuntimeError(
            f"Missing: {metadata_path}"
        )

    metadata = read_json(
        metadata_path
    )

    validate_metadata(
        model=model,
        position=position,
        expected_x=expected_x,
        expected_y=expected_y,
        metadata=metadata,
    )

    rows = read_csv(
        trial_path
    )

    if len(rows) != 100:
        raise RuntimeError(
            f"{model}/{position}: "
            f"expected 100 rows, "
            f"got {len(rows)}"
        )

    keyed = {}

    for row in rows:
        seed = int(
            row["noise_seed"]
        )

        variation = (
            row["variation_id"]
        )

        if seed not in EXPECTED_SEEDS:
            raise RuntimeError(
                f"{model}/{position}: "
                f"unexpected seed {seed}"
            )

        if (
            variation
            not in EXPECTED_VARIATIONS
        ):
            raise RuntimeError(
                f"{model}/{position}: "
                f"unexpected variation "
                f"{variation}"
            )

        x = float(
            row["object_x_m"]
        )

        y = float(
            row["object_y_m"]
        )

        if abs(
            x - expected_x
        ) > 1e-12:
            raise RuntimeError(
                f"{model}/{position}: "
                "trial x mismatch"
            )

        if abs(
            y - expected_y
        ) > 1e-12:
            raise RuntimeError(
                f"{model}/{position}: "
                "trial y mismatch"
            )

        success = int(
            row["success"]
        )

        if success not in (0, 1):
            raise RuntimeError(
                f"{model}/{position}: "
                "success is not binary"
            )

        key = (
            seed,
            variation,
        )

        if key in keyed:
            raise RuntimeError(
                f"{model}/{position}: "
                f"duplicate key {key}"
            )

        state = tuple(
            float(row[column])
            for column
            in STATE_COLUMNS
        )

        keyed[key] = {
            "success": success,
            "state": state,
        }

    expected_keys = {
        (
            seed,
            variation,
        )
        for seed
        in EXPECTED_SEEDS
        for variation
        in EXPECTED_VARIATIONS
    }

    if set(
        keyed
    ) != expected_keys:
        raise RuntimeError(
            f"{model}/{position}: "
            "paired key set mismatch"
        )

    return keyed


def validate_all_inputs():
    data = {}

    for (
        position,
        expected_x,
        expected_y,
    ) in POSITIONS:
        for model in MODELS:
            data[
                (
                    model,
                    position,
                )
            ] = load_position(
                model=model,
                position=position,
                expected_x=expected_x,
                expected_y=expected_y,
            )

    reference = data[
        (
            "smolvla",
            "nominal",
        )
    ]

    maximum_difference = 0.0

    print(
        "=== paired input validation ==="
    )

    for (
        position,
        _,
        _,
    ) in POSITIONS:
        position_max = 0.0

        for seed in EXPECTED_SEEDS:
            for variation in EXPECTED_VARIATIONS:
                key = (
                    seed,
                    variation,
                )

                ref_state = (
                    reference[
                        key
                    ][
                        "state"
                    ]
                )

                for model in MODELS:
                    state = (
                        data[
                            (
                                model,
                                position,
                            )
                        ][
                            key
                        ][
                            "state"
                        ]
                    )

                    diff = max(
                        abs(a - b)
                        for a, b
                        in zip(
                            ref_state,
                            state,
                        )
                    )

                    position_max = max(
                        position_max,
                        diff,
                    )

                    maximum_difference = max(
                        maximum_difference,
                        diff,
                    )

        print(
            f"{position:8s}: "
            "pairs=100, "
            "max_initial_state_diff="
            f"{position_max:.3e}"
        )

    if maximum_difference > 1e-12:
        raise RuntimeError(
            "Initial-state pairing "
            "validation failed"
        )

    print(
        "TOTAL PAIRED CONDITIONS: 500"
    )

    print(
        "PASS: all formal paired "
        "inputs and metadata match."
    )

    return data


def exact_variation_permutation_p(
    per_variation_difference,
):
    values = [
        per_variation_difference[
            variation
        ]
        for variation
        in EXPECTED_VARIATIONS
    ]

    observed_a = (
        sum(values[:5])
        / 5.0
    )

    observed_b = (
        sum(values[5:])
        / 15.0
    )

    observed = (
        observed_a
        - observed_b
    )

    total_sum = sum(
        values
    )

    extreme = 0
    total = 0

    tolerance = 1e-15

    for combination in (
        itertools.combinations(
            range(20),
            5,
        )
    ):
        subset_sum = sum(
            values[index]
            for index
            in combination
        )

        complement_sum = (
            total_sum
            - subset_sum
        )

        statistic = (
            subset_sum / 5.0
            - complement_sum / 15.0
        )

        if (
            abs(statistic)
            + tolerance
            >= abs(observed)
        ):
            extreme += 1

        total += 1

    if total != 15504:
        raise RuntimeError(
            f"Expected 15504 "
            f"permutations, got {total}"
        )

    p_value = (
        extreme
        / total
    )

    return {
        "block_a_mean_difference":
            observed_a,
        "block_b_mean_difference":
            observed_b,
        "block_a_minus_block_b":
            observed,
        "extreme_assignments":
            extreme,
        "total_assignments":
            total,
        "exact_two_sided_p":
            p_value,
    }


def write_csv(
    path,
    rows,
):
    if not rows:
        raise RuntimeError(
            f"No rows for {path}"
        )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                rows[0].keys()
            ),
        )

        writer.writeheader()
        writer.writerows(
            rows
        )


def run_analysis(
    data,
):
    paired_rows = []
    paired_raw_p = []

    interaction_rows = []
    interaction_raw_p = []

    variation_rows = []
    seed_rows = []

    for (
        position,
        expected_x,
        expected_y,
    ) in POSITIONS:
        smol = data[
            (
                "smolvla",
                position,
            )
        ]

        pi05 = data[
            (
                "pi05",
                position,
            )
        ]

        both_success = 0
        smolvla_only = 0
        pi05_only = 0
        both_fail = 0

        for key in smol:
            s = smol[
                key
            ][
                "success"
            ]

            p = pi05[
                key
            ][
                "success"
            ]

            if s == 1 and p == 1:
                both_success += 1
            elif s == 1 and p == 0:
                smolvla_only += 1
            elif s == 0 and p == 1:
                pi05_only += 1
            else:
                both_fail += 1

        smol_successes = (
            both_success
            + smolvla_only
        )

        pi_successes = (
            both_success
            + pi05_only
        )

        mcnemar_p = (
            exact_mcnemar_two_sided(
                smolvla_only,
                pi05_only,
            )
        )

        paired_raw_p.append(
            mcnemar_p
        )

        paired_rows.append(
            {
                "position_id":
                    position,
                "object_x_m":
                    expected_x,
                "object_y_m":
                    expected_y,
                "n_pairs":
                    100,
                "smolvla_successes":
                    smol_successes,
                "smolvla_success_rate":
                    smol_successes / 100.0,
                "pi05_successes":
                    pi_successes,
                "pi05_success_rate":
                    pi_successes / 100.0,
                "success_difference_pi05_minus_smolvla":
                    (
                        pi_successes
                        - smol_successes
                    )
                    / 100.0,
                "both_success":
                    both_success,
                "smolvla_only":
                    smolvla_only,
                "pi05_only":
                    pi05_only,
                "both_fail":
                    both_fail,
                "discordant_pairs":
                    (
                        smolvla_only
                        + pi05_only
                    ),
                "mcnemar_exact_two_sided_p":
                    mcnemar_p,
                "mcnemar_holm_adjusted_p":
                    None,
            }
        )

        per_variation = {}

        for variation in EXPECTED_VARIATIONS:
            smol_count = sum(
                smol[
                    (
                        seed,
                        variation,
                    )
                ][
                    "success"
                ]
                for seed
                in EXPECTED_SEEDS
            )

            pi_count = sum(
                pi05[
                    (
                        seed,
                        variation,
                    )
                ][
                    "success"
                ]
                for seed
                in EXPECTED_SEEDS
            )

            difference = (
                pi_count
                - smol_count
            ) / 5.0

            per_variation[
                variation
            ] = difference

            variation_rows.append(
                {
                    "position_id":
                        position,
                    "object_x_m":
                        expected_x,
                    "object_y_m":
                        expected_y,
                    "variation_id":
                        variation,
                    "variation_block":
                        (
                            "A_v00_v04"
                            if variation
                            in BLOCK_A
                            else
                            "B_v05_v19"
                        ),
                    "n_seeds":
                        5,
                    "smolvla_successes":
                        smol_count,
                    "smolvla_success_rate":
                        smol_count / 5.0,
                    "pi05_successes":
                        pi_count,
                    "pi05_success_rate":
                        pi_count / 5.0,
                    "mean_success_difference_pi05_minus_smolvla":
                        difference,
                }
            )

        interaction = (
            exact_variation_permutation_p(
                per_variation
            )
        )

        interaction_raw_p.append(
            interaction[
                "exact_two_sided_p"
            ]
        )

        interaction_rows.append(
            {
                "position_id":
                    position,
                "object_x_m":
                    expected_x,
                "object_y_m":
                    expected_y,
                "block_a_variations":
                    "v00-v04",
                "block_b_variations":
                    "v05-v19",
                "block_a_mean_difference_pi05_minus_smolvla":
                    interaction[
                        "block_a_mean_difference"
                    ],
                "block_b_mean_difference_pi05_minus_smolvla":
                    interaction[
                        "block_b_mean_difference"
                    ],
                "interaction_statistic_a_minus_b":
                    interaction[
                        "block_a_minus_block_b"
                    ],
                "extreme_assignments":
                    interaction[
                        "extreme_assignments"
                    ],
                "total_assignments":
                    interaction[
                        "total_assignments"
                    ],
                "permutation_exact_two_sided_p":
                    interaction[
                        "exact_two_sided_p"
                    ],
                "permutation_holm_adjusted_p":
                    None,
            }
        )

        for seed in EXPECTED_SEEDS:
            smol_count = sum(
                smol[
                    (
                        seed,
                        variation,
                    )
                ][
                    "success"
                ]
                for variation
                in EXPECTED_VARIATIONS
            )

            pi_count = sum(
                pi05[
                    (
                        seed,
                        variation,
                    )
                ][
                    "success"
                ]
                for variation
                in EXPECTED_VARIATIONS
            )

            seed_rows.append(
                {
                    "position_id":
                        position,
                    "object_x_m":
                        expected_x,
                    "object_y_m":
                        expected_y,
                    "noise_seed":
                        seed,
                    "n_variations":
                        20,
                    "smolvla_successes":
                        smol_count,
                    "smolvla_success_rate":
                        smol_count / 20.0,
                    "pi05_successes":
                        pi_count,
                    "pi05_success_rate":
                        pi_count / 20.0,
                    "success_difference_pi05_minus_smolvla":
                        (
                            pi_count
                            - smol_count
                        )
                        / 20.0,
                }
            )

    paired_adjusted = (
        holm_adjust(
            paired_raw_p
        )
    )

    for row, adjusted in zip(
        paired_rows,
        paired_adjusted,
    ):
        row[
            "mcnemar_holm_adjusted_p"
        ] = adjusted

    interaction_adjusted = (
        holm_adjust(
            interaction_raw_p
        )
    )

    for row, adjusted in zip(
        interaction_rows,
        interaction_adjusted,
    ):
        row[
            "permutation_holm_adjusted_p"
        ] = adjusted

    return {
        "paired":
            paired_rows,
        "interaction":
            interaction_rows,
        "variation":
            variation_rows,
        "seed":
            seed_rows,
    }


def main():
    args = parse_args()

    if (
        args.output_dir.exists()
        and not args.check_only
    ):
        raise RuntimeError(
            "Analysis output already exists: "
            f"{args.output_dir}"
        )

    data = validate_all_inputs()

    if args.check_only:
        print()
        print(
            "CHECK-ONLY PASSED"
        )
        print(
            "No analysis output was created."
        )
        return

    results = run_analysis(
        data
    )

    args.output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    paired_csv = (
        args.output_dir
        / "paired_position_comparison.csv"
    )

    interaction_csv = (
        args.output_dir
        / "variation_block_interaction.csv"
    )

    variation_csv = (
        args.output_dir
        / "per_variation_comparison.csv"
    )

    seed_csv = (
        args.output_dir
        / "per_seed_comparison.csv"
    )

    write_csv(
        paired_csv,
        results["paired"],
    )

    write_csv(
        interaction_csv,
        results["interaction"],
    )

    write_csv(
        variation_csv,
        results["variation"],
    )

    write_csv(
        seed_csv,
        results["seed"],
    )

    summary = {
        "experiment":
            "local_xy_variation_sensitivity_v1",
        "analysis_status":
            "formal_prespecified_diagnostic_analysis",
        "positions":
            [
                position
                for position, _, _
                in POSITIONS
            ],
        "paired_conditions_per_position":
            100,
        "total_paired_conditions":
            500,
        "tests": {
            "model_comparison":
                (
                    "exact two-sided McNemar "
                    "separately at each position"
                ),
            "model_comparison_multiple_testing":
                (
                    "Holm correction across "
                    "five positions"
                ),
            "variation_block_interaction":
                (
                    "exact two-sided permutation "
                    "over choose(20,5)=15504 "
                    "assignments separately "
                    "at each position"
                ),
            "variation_interaction_multiple_testing":
                (
                    "Holm correction across "
                    "five positions"
                ),
            "pooled_500_pair_mcnemar":
                False,
            "previous_results_pooled":
                False,
        },
        "paired_position_comparison":
            results["paired"],
        "variation_block_interaction":
            results["interaction"],
    }

    json_path = (
        args.output_dir
        / "analysis_summary.json"
    )

    json_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "=== paired position comparison ==="
    )

    for row in results["paired"]:
        print(
            f"{row['position_id']:8s} "
            f"Smol="
            f"{row['smolvla_successes']:3d}/100 "
            f"PI05="
            f"{row['pi05_successes']:3d}/100 "
            f"delta="
            f"{row['success_difference_pi05_minus_smolvla'] * 100:+5.1f}pt "
            f"discordant="
            f"{row['discordant_pairs']:3d} "
            f"p="
            f"{row['mcnemar_exact_two_sided_p']:.6f} "
            f"Holm="
            f"{row['mcnemar_holm_adjusted_p']:.6f}"
        )

    print()
    print(
        "=== variation-block interaction ==="
    )

    for row in results["interaction"]:
        print(
            f"{row['position_id']:8s} "
            f"A="
            f"{row['block_a_mean_difference_pi05_minus_smolvla']:+.3f} "
            f"B="
            f"{row['block_b_mean_difference_pi05_minus_smolvla']:+.3f} "
            f"A-B="
            f"{row['interaction_statistic_a_minus_b']:+.3f} "
            f"p="
            f"{row['permutation_exact_two_sided_p']:.6f} "
            f"Holm="
            f"{row['permutation_holm_adjusted_p']:.6f}"
        )

    print()
    print(
        "ANALYSIS PASSED"
    )


if __name__ == "__main__":
    main()
