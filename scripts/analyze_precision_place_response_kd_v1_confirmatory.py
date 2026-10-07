#!/usr/bin/env python3

from pathlib import Path
import csv
import json
from math import comb


ROOT = Path(__file__).resolve().parents[1]

RESULT_ROOT = (
    ROOT
    / "results/precision_place_response_kd_v1/confirmatory"
)

OUTPUT_ROOT = (
    ROOT
    / "results/precision_place_response_kd_v1/confirmatory_analysis"
)

POLICIES = {
    "Frozen": "frozen",
    "Matched": "local_matched_control_10",
    "Point-wise": "local_pointwise_kd_10",
    "Response": "local_response_kd_10",
    "pi0.5": "pi05_reference",
}

POSITIONS = [
    0.220,
    0.230,
    0.240,
    0.250,
    0.260,
]

TRAIN = {
    0.220,
    0.240,
    0.260,
}

UNSEEN = {
    0.230,
    0.250,
}

VARIATIONS = [
    f"d{i:02d}"
    for i in range(20)
]

SEEDS = [
    20261121,
    20261122,
    20261123,
    20261124,
    20261125,
]

COMPARISONS = [
    ("Response", "Matched"),
    ("Response", "Point-wise"),
    ("Response", "Frozen"),
    ("Matched", "Frozen"),
    ("Point-wise", "Frozen"),
    ("pi0.5", "Frozen"),
    ("pi0.5", "Response"),
]


def parse_success(value):
    x = float(value)

    if x == 1.0:
        return 1

    if x == 0.0:
        return 0

    raise RuntimeError(
        f"Non-binary success: {value}"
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


def load_policy(dirname):
    path = (
        RESULT_ROOT
        / dirname
        / "trial_summary.csv"
    )

    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(
            csv.DictReader(f)
        )

    if len(rows) != 500:
        raise RuntimeError(
            f"{dirname}: expected 500, got {len(rows)}"
        )

    mapping = {}

    for row in rows:
        key = (
            round(
                float(row["object_x_m"]),
                3,
            ),
            row["variation_id"],
            int(row["noise_seed"]),
        )

        if key in mapping:
            raise RuntimeError(
                f"Duplicate key: {dirname} {key}"
            )

        mapping[key] = parse_success(
            row["success"]
        )

    if set(mapping) != expected_keys():
        raise RuntimeError(
            f"Pairing key mismatch: {dirname}"
        )

    return mapping


def exact_mcnemar(left_only, right_only):
    n = left_only + right_only

    if n == 0:
        return 1.0

    k = min(
        left_only,
        right_only,
    )

    tail = sum(
        comb(n, i)
        for i in range(k + 1)
    ) / (2 ** n)

    return min(
        1.0,
        2.0 * tail,
    )


def select_keys(scope):
    keys = expected_keys()

    if scope == "overall":
        return keys

    if scope == "train":
        return {
            k for k in keys
            if k[0] in TRAIN
        }

    if scope == "unseen":
        return {
            k for k in keys
            if k[0] in UNSEEN
        }

    if scope.startswith("x="):
        x = round(
            float(
                scope.split("=")[1]
            ),
            3,
        )

        return {
            k for k in keys
            if k[0] == x
        }

    raise RuntimeError(
        f"Unknown scope: {scope}"
    )


def main():
    mappings = {
        label: load_policy(dirname)
        for label, dirname
        in POLICIES.items()
    }

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_rows = []

    for label, mapping in mappings.items():
        overall = sum(mapping.values())

        train = sum(
            value
            for key, value in mapping.items()
            if key[0] in TRAIN
        )

        unseen = sum(
            value
            for key, value in mapping.items()
            if key[0] in UNSEEN
        )

        row = {
            "policy": label,
            "overall_success": overall,
            "overall_total": 500,
            "overall_rate": overall / 500,
            "train_success": train,
            "train_total": 300,
            "train_rate": train / 300,
            "unseen_success": unseen,
            "unseen_total": 200,
            "unseen_rate": unseen / 200,
        }

        for x in POSITIONS:
            count = sum(
                value
                for key, value in mapping.items()
                if key[0] == round(x, 3)
            )

            row[
                f"x_{x:.3f}_success"
            ] = count

            row[
                f"x_{x:.3f}_rate"
            ] = count / 100

        summary_rows.append(row)

    summary_path = (
        OUTPUT_ROOT
        / "policy_summary.csv"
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
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            summary_rows
        )

    scopes = [
        "overall",
        "train",
        "unseen",
    ] + [
        f"x={x:.3f}"
        for x in POSITIONS
    ]

    paired_rows = []

    for left_name, right_name in COMPARISONS:
        left = mappings[left_name]
        right = mappings[right_name]

        for scope in scopes:
            keys = select_keys(
                scope
            )

            left_success = sum(
                left[k]
                for k in keys
            )

            right_success = sum(
                right[k]
                for k in keys
            )

            left_only = sum(
                left[k] == 1
                and right[k] == 0
                for k in keys
            )

            right_only = sum(
                left[k] == 0
                and right[k] == 1
                for k in keys
            )

            n = len(keys)

            paired_rows.append({
                "left": left_name,
                "right": right_name,
                "scope": scope,
                "n": n,
                "left_success": left_success,
                "right_success": right_success,
                "delta_success":
                    left_success
                    - right_success,
                "delta_percentage_points":
                    100.0
                    * (
                        left_success
                        - right_success
                    )
                    / n,
                "left_only_success":
                    left_only,
                "right_only_success":
                    right_only,
                "discordant":
                    left_only
                    + right_only,
                "mcnemar_exact_two_sided_p":
                    exact_mcnemar(
                        left_only,
                        right_only,
                    ),
            })

    paired_path = (
        OUTPUT_ROOT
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
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            paired_rows
        )

    metadata = {
        "analysis":
            "precision_place_response_kd_v1_confirmatory",
        "policies":
            POLICIES,
        "positions_m":
            POSITIONS,
        "training_positions_m":
            sorted(TRAIN),
        "unseen_positions_m":
            sorted(UNSEEN),
        "variations":
            VARIATIONS,
        "noise_seeds":
            SEEDS,
        "trials_per_policy":
            500,
        "paired_key":
            [
                "object_x_m",
                "variation_id",
                "noise_seed",
            ],
        "mcnemar":
            "exact two-sided binomial on discordant paired trials",
        "important_limit":
            (
                "Trial-level McNemar is reported as a paired "
                "descriptive/inferential analysis, but repeated "
                "variation/seed structure may induce dependence; "
                "do not interpret trial-level p-values as fully "
                "independent experimental replications."
            ),
    }

    (
        OUTPUT_ROOT
        / "metadata.json"
    ).write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=== POLICY SUMMARY ===")

    for row in summary_rows:
        print(
            f"{row['policy']:<10} "
            f"overall={row['overall_rate']*100:5.1f}% "
            f"train={row['train_rate']*100:5.1f}% "
            f"unseen={row['unseen_rate']*100:5.1f}%"
        )

    print()
    print("=== PRIMARY PAIRED COMPARISONS ===")

    for row in paired_rows:
        if (
            row["scope"]
            in {
                "overall",
                "train",
                "unseen",
            }
            and (
                row["left"],
                row["right"],
            )
            in {
                ("Response", "Matched"),
                ("Response", "Point-wise"),
                ("Response", "Frozen"),
                ("pi0.5", "Frozen"),
            }
        ):
            print(
                f"{row['left']:>10} vs "
                f"{row['right']:<10} "
                f"{row['scope']:<7} "
                f"delta={row['delta_percentage_points']:+6.2f}pt "
                f"L-only={row['left_only_success']:3d} "
                f"R-only={row['right_only_success']:3d} "
                f"p={row['mcnemar_exact_two_sided_p']:.6g}"
            )

    print()
    print("CONFIRMATORY ANALYSIS: PASS")
    print("summary:", summary_path)
    print("paired :", paired_path)


if __name__ == "__main__":
    main()
