#!/usr/bin/env python3

from pathlib import Path
import csv
import json
import math


ROOT = Path(__file__).resolve().parents[1]

FINAL = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "final"
)

OUTPUT = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "final_analysis.json"
)

MATCHED = "matched_control"
RESPONSE = "direct_response_lambda100"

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


def load_policy(name):
    path = (
        FINAL
        / name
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
            f"{name}: expected 500 rows, got {len(rows)}"
        )

    result = {}

    for row in rows:
        key = (
            int(
                row["noise_seed"]
            ),
            row["variation_id"],
            round(
                float(
                    row["object_x_m"]
                ),
                3,
            ),
        )

        if key in result:
            raise RuntimeError(
                f"{name}: duplicate {key}"
            )

        value = int(
            float(
                row["success"]
            )
        )

        if value not in {
            0,
            1,
        }:
            raise RuntimeError(
                f"{name}: nonbinary success"
            )

        result[key] = value

    return result


def exact_mcnemar_p(
    matched_only,
    response_only,
):
    n = (
        matched_only
        + response_only
    )

    if n == 0:
        return 1.0

    k = min(
        matched_only,
        response_only,
    )

    tail = sum(
        math.comb(
            n,
            i,
        )
        for i in range(
            k + 1
        )
    ) / (
        2 ** n
    )

    return min(
        1.0,
        2.0 * tail,
    )


def analyze_subset(
    matched,
    response,
    predicate,
):
    keys = [
        key
        for key in matched
        if predicate(
            key[2]
        )
    ]

    m_success = sum(
        matched[key]
        for key in keys
    )

    r_success = sum(
        response[key]
        for key in keys
    )

    m_only = sum(
        matched[key] == 1
        and response[key] == 0
        for key in keys
    )

    r_only = sum(
        matched[key] == 0
        and response[key] == 1
        for key in keys
    )

    total = len(
        keys
    )

    return {
        "matched_successes":
            m_success,

        "response_successes":
            r_success,

        "total":
            total,

        "delta_percentage_points":
            100.0
            * (
                r_success
                - m_success
            )
            / total,

        "discordant_matched_only":
            m_only,

        "discordant_response_only":
            r_only,

        "exact_mcnemar_p":
            exact_mcnemar_p(
                m_only,
                r_only,
            ),
    }


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output exists: {OUTPUT}"
        )

    matched = load_policy(
        MATCHED
    )

    response = load_policy(
        RESPONSE
    )

    if set(matched) != set(response):
        raise RuntimeError(
            "Final pairing keys differ."
        )

    analyses = {
        "overall":
            analyze_subset(
                matched,
                response,
                lambda _x: True,
            ),

        "training_positions":
            analyze_subset(
                matched,
                response,
                lambda x: x in TRAIN,
            ),

        "unseen_interpolation_positions":
            analyze_subset(
                matched,
                response,
                lambda x: x in UNSEEN,
            ),
    }

    per_x = {}

    for x in POSITIONS:
        per_x[
            f"{x:.3f}"
        ] = analyze_subset(
            matched,
            response,
            lambda value, x=x:
                value == x,
        )

    payload = {
        "experiment_id":
            "precision_place_direct_response_kd_v3",

        "comparison":
            {
                "matched":
                    MATCHED,

                "response":
                    RESPONSE,
            },

        "paired":
            True,

        "analyses":
            analyses,

        "per_x":
            per_x,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "=== FINAL PAIRED ANALYSIS ==="
    )

    for name, result in (
        analyses.items()
    ):
        print(
            f"{name:<32} "
            f"Matched="
            f"{result['matched_successes']:3d}/"
            f"{result['total']} "
            f"Response="
            f"{result['response_successes']:3d}/"
            f"{result['total']} "
            f"delta="
            f"{result['delta_percentage_points']:+.2f}pt "
            f"discordant="
            f"{result['discordant_matched_only']}/"
            f"{result['discordant_response_only']} "
            f"p="
            f"{result['exact_mcnemar_p']:.8f}"
        )

    print()

    for x in POSITIONS:
        result = per_x[
            f"{x:.3f}"
        ]

        print(
            f"x={x:.3f} "
            f"Matched="
            f"{result['matched_successes']:3d}/100 "
            f"Response="
            f"{result['response_successes']:3d}/100 "
            f"delta="
            f"{result['delta_percentage_points']:+.2f}pt "
            f"p="
            f"{result['exact_mcnemar_p']:.8f}"
        )

    print()
    print(
        "saved:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
