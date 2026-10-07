#!/usr/bin/env python3

from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parents[1]

DEV = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "development"
)

OUTPUT = (
    ROOT
    / "results/"
    "precision_place_direct_response_kd_v3/"
    "development_selection.json"
)

POLICIES = {
    "matched_control": {
        "lambda_multiplier": 0.0,
    },
    "direct_response_lambda025": {
        "lambda_multiplier": 0.25,
    },
    "direct_response_lambda050": {
        "lambda_multiplier": 0.50,
    },
    "direct_response_lambda100": {
        "lambda_multiplier": 1.00,
    },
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
    f"e{i:02d}"
    for i in range(10)
]

SEEDS = [
    20270121,
    20270122,
    20270123,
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


def load_policy(name):
    path = (
        DEV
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

    if len(rows) != 150:
        raise RuntimeError(
            f"{name}: expected 150 rows, got {len(rows)}"
        )

    mapping = {}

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

        if key in mapping:
            raise RuntimeError(
                f"{name}: duplicate {key}"
            )

        mapping[key] = parse_success(
            row["success"]
        )

    if set(mapping) != expected_keys():
        raise RuntimeError(
            f"{name}: pairing keys differ"
        )

    return mapping


def summarize(mapping):
    overall = sum(
        mapping.values()
    )

    train = sum(
        success
        for (
            x,
            _variation,
            _seed,
        ), success
        in mapping.items()
        if x in TRAIN
    )

    unseen = sum(
        success
        for (
            x,
            _variation,
            _seed,
        ), success
        in mapping.items()
        if x in UNSEEN
    )

    per_x = {}

    for x in POSITIONS:
        per_x[f"{x:.3f}"] = sum(
            success
            for (
                key_x,
                _variation,
                _seed,
            ), success
            in mapping.items()
            if key_x == round(x, 3)
        )

    return {
        "overall_successes":
            overall,
        "overall_total":
            150,
        "train_successes":
            train,
        "train_total":
            90,
        "unseen_successes":
            unseen,
        "unseen_total":
            60,
        "per_x_successes":
            per_x,
    }


def main():
    mappings = {
        name:
            load_policy(name)
        for name
        in POLICIES
    }

    metrics = {
        name:
            summarize(mapping)
        for name, mapping
        in mappings.items()
    }

    matched = metrics[
        "matched_control"
    ]

    eligible = []

    for name in [
        "direct_response_lambda025",
        "direct_response_lambda050",
        "direct_response_lambda100",
    ]:
        m = metrics[name]

        is_eligible = (
            m["overall_successes"]
            > matched[
                "overall_successes"
            ]
            and
            m["unseen_successes"]
            >= matched[
                "unseen_successes"
            ]
        )

        m["eligible"] = (
            is_eligible
        )

        if is_eligible:
            eligible.append(
                name
            )

    selected = None

    if eligible:
        selected = sorted(
            eligible,
            key=lambda name: (
                -metrics[name][
                    "overall_successes"
                ],
                -metrics[name][
                    "unseen_successes"
                ],
                POLICIES[name][
                    "lambda_multiplier"
                ],
            ),
        )[0]

    payload = {
        "experiment_id":
            "precision_place_direct_response_kd_v3",
        "development_only":
            True,
        "selection_rule": {
            "eligibility":
                (
                    "overall successes strictly greater "
                    "than matched control and unseen "
                    "successes greater than or equal "
                    "to matched control"
                ),
            "primary":
                "largest overall success count",
            "tie_break_1":
                "largest unseen success count",
            "tie_break_2":
                "smaller lambda multiplier",
            "no_eligible_candidate":
                (
                    "do not open final evaluation; "
                    "proceed to separately designed "
                    "Direct Response Loss experiment"
                ),
        },
        "metrics":
            metrics,
        "lambda_multipliers": {
            name:
                cfg["lambda_multiplier"]
            for name, cfg
            in POLICIES.items()
        },
        "eligible_candidates":
            eligible,
        "selected_candidate":
            selected,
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

    print("=== DEVELOPMENT SUMMARY ===")

    for name in POLICIES:
        m = metrics[name]

        print(
            f"{name:<25} "
            f"overall={m['overall_successes']:3d}/150 "
            f"train={m['train_successes']:3d}/90 "
            f"unseen={m['unseen_successes']:2d}/60"
        )

    print()
    print(
        "eligible:",
        eligible,
    )

    print(
        "selected:",
        selected,
    )

    print(
        "saved:",
        OUTPUT,
    )


if __name__ == "__main__":
    main()
