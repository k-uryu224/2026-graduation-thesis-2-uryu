#!/usr/bin/env python3

import argparse
import csv
import json
import math
from pathlib import Path


TAGS = [
    "m030", "m025", "m020", "m015",
    "m010", "m005", "p000", "p005",
    "p010", "p015", "p020", "p025",
    "p030",
]

INITIAL_STATE_COLUMNS = [
    f"initial_state_{i}" for i in range(6)
]


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smolvla-root",
        type=Path,
        default=Path(
            "results/y_axis_dense_v1/"
            "dense_characterization/smolvla"
        ),
    )

    parser.add_argument(
        "--pi05-root",
        type=Path,
        default=Path(
            "results/y_axis_dense_v1/"
            "dense_characterization/pi05"
        ),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "results/y_axis_dense_v1/analysis"
        ),
    )

    parser.add_argument(
        "--check-only",
        action="store_true",
    )

    return parser.parse_args()


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(csv.DictReader(f))


def load_json(path):
    with path.open(
        encoding="utf-8",
    ) as f:
        return json.load(f)


def normalized_key(row):
    return (
        int(row["noise_seed"]),
        row["variation_id"],
        round(float(row["object_x_m"]), 9),
        round(float(row["object_y_m"]), 9),
    )


def wilson_interval(successes, n, z=1.959963984540054):
    if n == 0:
        return float("nan"), float("nan")

    p = successes / n
    z2 = z * z

    denominator = 1.0 + z2 / n

    center = (
        p
        + z2 / (2.0 * n)
    ) / denominator

    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / n
            + z2 / (4.0 * n * n)
        )
        / denominator
    )

    return center - half, center + half


def exact_mcnemar_two_sided(smol_only, pi_only):
    discordant = smol_only + pi_only

    if discordant == 0:
        return 1.0

    k = min(smol_only, pi_only)

    lower_tail = sum(
        math.comb(discordant, i)
        for i in range(k + 1)
    ) / (2 ** discordant)

    return min(1.0, 2.0 * lower_tail)


def holm_adjust(raw_p_values):
    m = len(raw_p_values)

    order = sorted(
        range(m),
        key=lambda i: raw_p_values[i],
    )

    adjusted = [1.0] * m
    running_max = 0.0

    for rank, index in enumerate(order):
        multiplier = m - rank
        value = min(
            1.0,
            raw_p_values[index] * multiplier,
        )

        running_max = max(
            running_max,
            value,
        )

        adjusted[index] = running_max

    return adjusted


def validate_metadata(smol_meta, pi_meta, tag):
    fields = [
        "object_x_m",
        "object_y_m",
        "training_object_y_m",
        "y_position_type",
        "training_anchor_x_m",
        "variation_ids",
        "noise_seeds",
        "frames",
        "fps",
        "success_minimum_lift_m",
        "success_hold_duration_s",
        "execution_horizon",
        "script_or_ik_during_rollout",
        "completed_trials",
    ]

    for field in fields:
        if smol_meta[field] != pi_meta[field]:
            raise RuntimeError(
                f"{tag}: metadata mismatch for "
                f"{field}: "
                f"{smol_meta[field]!r} != "
                f"{pi_meta[field]!r}"
            )


def load_and_validate_pair(
    smol_root,
    pi_root,
    tag,
):
    smol_csv = (
        smol_root / tag / "trial_summary.csv"
    )

    pi_csv = (
        pi_root / tag / "trial_summary.csv"
    )

    smol_meta_path = (
        smol_root / tag / "metadata.json"
    )

    pi_meta_path = (
        pi_root / tag / "metadata.json"
    )

    for path in [
        smol_csv,
        pi_csv,
        smol_meta_path,
        pi_meta_path,
    ]:
        if not path.is_file():
            raise FileNotFoundError(path)

    smol_rows = read_csv(smol_csv)
    pi_rows = read_csv(pi_csv)

    if len(smol_rows) != 25:
        raise RuntimeError(
            f"{tag}: SmolVLA has "
            f"{len(smol_rows)} rows, expected 25"
        )

    if len(pi_rows) != 25:
        raise RuntimeError(
            f"{tag}: PI05 has "
            f"{len(pi_rows)} rows, expected 25"
        )

    smol_by_key = {
        normalized_key(row): row
        for row in smol_rows
    }

    pi_by_key = {
        normalized_key(row): row
        for row in pi_rows
    }

    if len(smol_by_key) != len(smol_rows):
        raise RuntimeError(
            f"{tag}: duplicate SmolVLA paired key"
        )

    if len(pi_by_key) != len(pi_rows):
        raise RuntimeError(
            f"{tag}: duplicate PI05 paired key"
        )

    if smol_by_key.keys() != pi_by_key.keys():
        missing_pi = sorted(
            smol_by_key.keys()
            - pi_by_key.keys()
        )

        missing_smol = sorted(
            pi_by_key.keys()
            - smol_by_key.keys()
        )

        raise RuntimeError(
            f"{tag}: paired keys mismatch\n"
            f"missing from PI05: {missing_pi}\n"
            f"missing from SmolVLA: {missing_smol}"
        )

    maximum_state_difference = 0.0

    for key in smol_by_key:
        smol_row = smol_by_key[key]
        pi_row = pi_by_key[key]

        for column in INITIAL_STATE_COLUMNS:
            difference = abs(
                float(smol_row[column])
                - float(pi_row[column])
            )

            maximum_state_difference = max(
                maximum_state_difference,
                difference,
            )

    if maximum_state_difference > 1e-12:
        raise RuntimeError(
            f"{tag}: initial states differ; "
            f"max difference="
            f"{maximum_state_difference}"
        )

    smol_meta = load_json(smol_meta_path)
    pi_meta = load_json(pi_meta_path)

    validate_metadata(
        smol_meta,
        pi_meta,
        tag,
    )

    return (
        smol_by_key,
        pi_by_key,
        maximum_state_difference,
    )


def analyze_tag(
    tag,
    smol_by_key,
    pi_by_key,
):
    both_success = 0
    smol_only = 0
    pi_only = 0
    both_fail = 0

    for key in sorted(smol_by_key):
        smol_success = int(
            smol_by_key[key]["success"]
        )

        pi_success = int(
            pi_by_key[key]["success"]
        )

        if smol_success and pi_success:
            both_success += 1
        elif smol_success:
            smol_only += 1
        elif pi_success:
            pi_only += 1
        else:
            both_fail += 1

    n = (
        both_success
        + smol_only
        + pi_only
        + both_fail
    )

    smol_successes = (
        both_success
        + smol_only
    )

    pi_successes = (
        both_success
        + pi_only
    )

    smol_rate = smol_successes / n
    pi_rate = pi_successes / n

    smol_ci_low, smol_ci_high = (
        wilson_interval(
            smol_successes,
            n,
        )
    )

    pi_ci_low, pi_ci_high = (
        wilson_interval(
            pi_successes,
            n,
        )
    )

    p_value = exact_mcnemar_two_sided(
        smol_only,
        pi_only,
    )

    first_key = next(
        iter(smol_by_key)
    )

    object_y_m = first_key[3]

    return {
        "tag": tag,
        "object_y_m": object_y_m,
        "object_y_mm": object_y_m * 1000.0,
        "n_pairs": n,
        "smolvla_successes": smol_successes,
        "smolvla_success_rate": smol_rate,
        "smolvla_wilson95_low": smol_ci_low,
        "smolvla_wilson95_high": smol_ci_high,
        "pi05_successes": pi_successes,
        "pi05_success_rate": pi_rate,
        "pi05_wilson95_low": pi_ci_low,
        "pi05_wilson95_high": pi_ci_high,
        "success_difference_pi05_minus_smolvla":
            pi_rate - smol_rate,
        "both_success": both_success,
        "smolvla_only": smol_only,
        "pi05_only": pi_only,
        "both_fail": both_fail,
        "discordant_pairs":
            smol_only + pi_only,
        "mcnemar_exact_two_sided_p":
            p_value,
    }


def main():
    args = parse_args()

    smol_root = args.smolvla_root.resolve()
    pi_root = args.pi05_root.resolve()

    validated = {}

    print("=== paired input validation ===")

    total_pairs = 0

    for tag in TAGS:
        (
            smol_by_key,
            pi_by_key,
            state_diff,
        ) = load_and_validate_pair(
            smol_root,
            pi_root,
            tag,
        )

        validated[tag] = (
            smol_by_key,
            pi_by_key,
        )

        total_pairs += len(smol_by_key)

        y_mm = (
            next(iter(smol_by_key))[3]
            * 1000.0
        )

        print(
            f"{tag}: "
            f"y={y_mm:+.0f} mm, "
            f"pairs={len(smol_by_key)}, "
            f"max_initial_state_diff="
            f"{state_diff:.3e}"
        )

    if total_pairs != 325:
        raise RuntimeError(
            f"total paired rows={total_pairs}, "
            "expected 325"
        )

    print(
        f"TOTAL PAIRED ROWS: {total_pairs}"
    )
    print(
        "PASS: all paired inputs and metadata match."
    )

    if args.check_only:
        print(
            "CHECK-ONLY PASSED: "
            "no analysis files written."
        )
        return

    rows = []

    for tag in TAGS:
        smol_by_key, pi_by_key = validated[tag]

        rows.append(
            analyze_tag(
                tag,
                smol_by_key,
                pi_by_key,
            )
        )

    adjusted = holm_adjust(
        [
            row["mcnemar_exact_two_sided_p"]
            for row in rows
        ]
    )

    for row, adjusted_p in zip(
        rows,
        adjusted,
    ):
        row[
            "mcnemar_holm_adjusted_p"
        ] = adjusted_p

    output_dir = args.output_dir.resolve()

    if output_dir.exists():
        raise RuntimeError(
            f"Output directory already exists: "
            f"{output_dir}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    csv_path = (
        output_dir
        / "paired_position_comparison.csv"
    )

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "analysis": "y_axis_dense_v1_paired",
        "paired_key": [
            "object_y_m",
            "variation_id",
            "noise_seed",
        ],
        "positions": len(rows),
        "pairs_per_position": 25,
        "total_paired_rows": 325,
        "mcnemar": {
            "test": "exact_two_sided",
            "multiple_testing":
                "Holm correction across 13 planned y positions",
        },
        "confidence_intervals":
            "Wilson 95% interval for each model success rate",
        "important_note":
            (
                "No pooled McNemar test is performed across "
                "all 325 rows because the same variation/seed "
                "conditions are reused across y positions."
            ),
        "rows": rows,
    }

    json_path = (
        output_dir
        / "paired_position_comparison.json"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("=== paired comparison ===")

    for row in rows:
        print(
            f"y={row['object_y_mm']:+5.0f} mm  "
            f"Smol={row['smolvla_successes']:2d}/25  "
            f"PI05={row['pi05_successes']:2d}/25  "
            f"delta="
            f"{row['success_difference_pi05_minus_smolvla']*100:+5.1f}pt  "
            f"discordant="
            f"{row['discordant_pairs']:2d}  "
            f"p={row['mcnemar_exact_two_sided_p']:.6f}  "
            f"Holm={row['mcnemar_holm_adjusted_p']:.6f}"
        )

    print()
    print("CSV:", csv_path)
    print("JSON:", json_path)
    print("PAIRED ANALYSIS PASSED")


if __name__ == "__main__":
    main()
