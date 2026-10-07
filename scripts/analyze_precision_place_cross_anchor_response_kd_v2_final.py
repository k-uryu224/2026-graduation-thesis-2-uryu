#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import math


ROOT = Path(__file__).resolve().parents[1]

RESULT_ROOT = (
    ROOT
    / "results/"
    "precision_place_cross_anchor_response_kd_v2/"
    "final"
)

OUTPUT_ROOT = (
    ROOT
    / "results/"
    "precision_place_cross_anchor_response_kd_v2/"
    "final_analysis"
)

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
    f"f{i:02d}"
    for i in range(20)
]

SEEDS = [
    20261211,
    20261212,
    20261213,
    20261214,
    20261215,
]


def parse_success(value):
    value = float(value)

    if value == 0.0:
        return 0

    if value == 1.0:
        return 1

    raise RuntimeError(
        f"Non-binary success: {value}"
    )


def load_policy(name):
    path = (
        RESULT_ROOT
        / name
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

    if len(rows) != 500:
        raise RuntimeError(
            f"{name}: expected 500 rows, got {len(rows)}"
        )

    data = {}

    for row in rows:
        key = (
            round(
                float(
                    row["object_x_m"]
                ),
                3,
            ),
            row["variation_id"],
            int(row["noise_seed"]),
        )

        if key in data:
            raise RuntimeError(
                f"Duplicate key: {key}"
            )

        data[key] = parse_success(
            row["success"]
        )

    expected = {
        (
            round(x, 3),
            variation,
            seed,
        )
        for x in POSITIONS
        for variation in VARIATIONS
        for seed in SEEDS
    }

    if set(data) != expected:
        raise RuntimeError(
            f"{name}: final pairing differs"
        )

    return data


def exact_mcnemar(b, c):
    n = b + c

    if n == 0:
        return 1.0

    k = min(b, c)

    probability = sum(
        math.comb(n, i)
        for i in range(k + 1)
    ) / (2 ** n)

    return min(
        1.0,
        2.0 * probability,
    )


def compare(
    matched,
    response,
    keys,
):
    matched_success = sum(
        matched[k]
        for k in keys
    )

    response_success = sum(
        response[k]
        for k in keys
    )

    response_only = sum(
        1
        for k in keys
        if (
            response[k] == 1
            and matched[k] == 0
        )
    )

    matched_only = sum(
        1
        for k in keys
        if (
            response[k] == 0
            and matched[k] == 1
        )
    )

    n = len(keys)

    return {
        "n":
            n,
        "matched_successes":
            matched_success,
        "response_successes":
            response_success,
        "matched_rate":
            matched_success / n,
        "response_rate":
            response_success / n,
        "delta_percentage_points":
            (
                response_success
                - matched_success
            ) / n * 100.0,
        "response_only":
            response_only,
        "matched_only":
            matched_only,
        "mcnemar_exact_two_sided_p":
            exact_mcnemar(
                response_only,
                matched_only,
            ),
    }


def main():
    matched = load_policy(
        "matched_control"
    )

    response = load_policy(
        "cross_response_alpha100"
    )

    assert set(matched) == set(response)

    all_keys = sorted(
        matched.keys()
    )

    train_keys = [
        key
        for key in all_keys
        if key[0] in TRAIN
    ]

    unseen_keys = [
        key
        for key in all_keys
        if key[0] in UNSEEN
    ]

    results = {
        "overall":
            compare(
                matched,
                response,
                all_keys,
            ),
        "training_positions":
            compare(
                matched,
                response,
                train_keys,
            ),
        "unseen_interpolation_positions":
            compare(
                matched,
                response,
                unseen_keys,
            ),
        "per_position": {},
    }

    for x in POSITIONS:
        keys = [
            key
            for key in all_keys
            if key[0] == round(x, 3)
        ]

        results[
            "per_position"
        ][
            f"{x:.3f}"
        ] = compare(
            matched,
            response,
            keys,
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    out = (
        OUTPUT_ROOT
        / "paired_analysis.json"
    )

    out.write_text(
        json.dumps(
            results,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print("=== FINAL PAIRED ANALYSIS ===")

    for scope in [
        "overall",
        "training_positions",
        "unseen_interpolation_positions",
    ]:
        r = results[scope]

        print(
            f"{scope:<32} "
            f"Matched={r['matched_successes']:3d}/{r['n']:3d} "
            f"Response={r['response_successes']:3d}/{r['n']:3d} "
            f"delta={r['delta_percentage_points']:+.2f}pt "
            f"discordant={r['response_only']}/{r['matched_only']} "
            f"p={r['mcnemar_exact_two_sided_p']:.8f}"
        )

    print()
    print("=== PER POSITION ===")

    for x, r in results[
        "per_position"
    ].items():
        print(
            f"x={x} "
            f"Matched={r['matched_successes']:3d}/{r['n']:3d} "
            f"Response={r['response_successes']:3d}/{r['n']:3d} "
            f"delta={r['delta_percentage_points']:+.2f}pt "
            f"p={r['mcnemar_exact_two_sided_p']:.8f}"
        )

    print()
    print("saved:", out)


if __name__ == "__main__":
    main()
