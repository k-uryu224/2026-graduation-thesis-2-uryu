#!/usr/bin/env python3

import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev


ROOT = Path.cwd()

STABLE = (
    ROOT
    / "results/closed_loop_replay_stability_v1/"
      "stable_pair_characterization_v1/stable_pairs.csv"
)

RESPONSE = (
    ROOT
    / "results/x_axis_action_response_v1/"
      "analysis/paired_action_responses.csv"
)

OUT = (
    ROOT
    / "results/x_axis_action_response_v1/"
      "stable_pair_action_response_v1"
)

MODELS = ["smolvla", "pi05"]

ACTIONS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]

POSITIONS = [
    "x_m005",
    "x_p005",
]

ZERO_TOL = 1e-6


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(csv.DictReader(f))


def write_csv(path, fields, rows):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def sd(values):
    if len(values) <= 1:
        return 0.0
    return stdev(values)


# ------------------------------------------------------------
# 1. Stable 35 pairs
# ------------------------------------------------------------

stable_rows = read_csv(STABLE)

if len(stable_rows) != 35:
    raise RuntimeError(
        f"Expected 35 stable pairs, got {len(stable_rows)}"
    )

stable = {}

for row in stable_rows:
    key = (
        row["position_id"],
        row["variation_id"],
        int(row["noise_seed"]),
    )

    if key in stable:
        raise RuntimeError(
            f"Duplicate stable condition: {key}"
        )

    stable[key] = {
        "pair_index":
            int(row["pair_index"]),
        "position_id":
            row["position_id"],
        "variation_id":
            row["variation_id"],
        "noise_seed":
            int(row["noise_seed"]),
    }


position_counts = defaultdict(int)

for key in stable:
    position_counts[key[0]] += 1

assert position_counts["x_m005"] == 14
assert position_counts["x_p005"] == 21


# ------------------------------------------------------------
# 2. Filter frozen Action Response rows
# ------------------------------------------------------------

response_rows = read_csv(RESPONSE)

required = {
    "model",
    "position_id",
    "variation_id",
    "noise_seed",
    "action_step",
    "action_name",
    "response_postprocessed",
    "response_clipped",
}

missing = required - set(
    response_rows[0]
)

if missing:
    raise RuntimeError(
        f"Missing Action Response columns: {sorted(missing)}"
    )


joined = []

for row in response_rows:

    key = (
        row["position_id"],
        row["variation_id"],
        int(row["noise_seed"]),
    )

    if key not in stable:
        continue

    model = row["model"]

    if model not in MODELS:
        raise RuntimeError(
            f"Unexpected model: {model}"
        )

    action = row["action_name"]

    if action not in ACTIONS:
        raise RuntimeError(
            f"Unexpected action: {action}"
        )

    joined.append(
        {
            "pair_index":
                stable[key]["pair_index"],
            "position_id":
                row["position_id"],
            "variation_id":
                row["variation_id"],
            "noise_seed":
                int(row["noise_seed"]),
            "model":
                model,
            "action_step":
                int(row["action_step"]),
            "action_name":
                action,
            "response_postprocessed":
                float(
                    row["response_postprocessed"]
                ),
            "response_clipped":
                float(
                    row["response_clipped"]
                ),
        }
    )


EXPECTED = 35 * 2 * 50 * 6

if len(joined) != EXPECTED:
    raise RuntimeError(
        f"Expected {EXPECTED} joined rows, "
        f"got {len(joined)}"
    )


# ------------------------------------------------------------
# 3. Validate every stable condition has complete response
# ------------------------------------------------------------

grouped = defaultdict(list)

for row in joined:
    key = (
        row["pair_index"],
        row["position_id"],
        row["model"],
        row["action_name"],
    )
    grouped[key].append(row)


expected_groups = 35 * 2 * 6

if len(grouped) != expected_groups:
    raise RuntimeError(
        f"Expected {expected_groups} pair/model/action groups, "
        f"got {len(grouped)}"
    )


for key, rows in grouped.items():

    if len(rows) != 50:
        raise RuntimeError(
            f"{key}: expected 50 action steps, "
            f"got {len(rows)}"
        )

    steps = sorted(
        row["action_step"]
        for row in rows
    )

    if steps != list(range(50)):
        raise RuntimeError(
            f"{key}: action steps are not 0..49"
        )


# ------------------------------------------------------------
# 4. Pair-level response features
# ------------------------------------------------------------

pair_features = []

for (
    pair_index,
    position,
    model,
    action,
), rows in sorted(
    grouped.items()
):

    rows = sorted(
        rows,
        key=lambda row: row["action_step"],
    )

    values = [
        row["response_postprocessed"]
        for row in rows
    ]

    clipped = [
        row["response_clipped"]
        for row in rows
    ]

    first = values[0]
    final = values[-1]
    chunk_mean = mean(values)
    chunk_abs_mean = mean(
        abs(value)
        for value in values
    )
    chunk_rms = math.sqrt(
        mean(
            value * value
            for value in values
        )
    )

    positive_fraction = sum(
        value > ZERO_TOL
        for value in values
    ) / 50.0

    negative_fraction = sum(
        value < -ZERO_TOL
        for value in values
    ) / 50.0

    near_zero_fraction = sum(
        abs(value) <= ZERO_TOL
        for value in values
    ) / 50.0

    source = next(
        row
        for row in stable_rows
        if int(row["pair_index"]) == pair_index
    )

    pair_features.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                position,
            "variation_id":
                source["variation_id"],
            "noise_seed":
                int(source["noise_seed"]),
            "model":
                model,
            "action_name":
                action,
            "first_step_response":
                first,
            "final_step_response":
                final,
            "chunk_mean_response":
                chunk_mean,
            "chunk_abs_mean_response":
                chunk_abs_mean,
            "chunk_rms_response":
                chunk_rms,
            "positive_step_fraction":
                positive_fraction,
            "negative_step_fraction":
                negative_fraction,
            "near_zero_step_fraction":
                near_zero_fraction,
            "chunk_mean_response_clipped":
                mean(clipped),
        }
    )


if len(pair_features) != 35 * 2 * 6:
    raise RuntimeError(
        "Unexpected pair feature count"
    )


# ------------------------------------------------------------
# 5. Position x model x joint summary
# ------------------------------------------------------------

summary_rows = []

for position in POSITIONS:

    expected_pairs = (
        14
        if position == "x_m005"
        else 21
    )

    for model in MODELS:

        for action in ACTIONS:

            rows = [
                row
                for row in pair_features
                if (
                    row["position_id"] == position
                    and row["model"] == model
                    and row["action_name"] == action
                )
            ]

            if len(rows) != expected_pairs:
                raise RuntimeError(
                    f"{position}/{model}/{action}: "
                    f"expected {expected_pairs}, got {len(rows)}"
                )

            first = [
                row["first_step_response"]
                for row in rows
            ]

            chunk = [
                row["chunk_mean_response"]
                for row in rows
            ]

            abs_chunk = [
                row["chunk_abs_mean_response"]
                for row in rows
            ]

            rms = [
                row["chunk_rms_response"]
                for row in rows
            ]

            summary_rows.append(
                {
                    "position_id":
                        position,
                    "model":
                        model,
                    "action_name":
                        action,
                    "stable_pair_units":
                        len(rows),
                    "first_step_mean":
                        mean(first),
                    "first_step_median":
                        median(first),
                    "first_step_sd_across_pairs":
                        sd(first),
                    "chunk_mean_response_mean":
                        mean(chunk),
                    "chunk_mean_response_median":
                        median(chunk),
                    "chunk_mean_response_sd_across_pairs":
                        sd(chunk),
                    "chunk_abs_mean_response_mean":
                        mean(abs_chunk),
                    "chunk_rms_response_mean":
                        mean(rms),
                    "pair_positive_chunk_mean_count":
                        sum(
                            value > ZERO_TOL
                            for value in chunk
                        ),
                    "pair_negative_chunk_mean_count":
                        sum(
                            value < -ZERO_TOL
                            for value in chunk
                        ),
                    "pair_near_zero_chunk_mean_count":
                        sum(
                            abs(value) <= ZERO_TOL
                            for value in chunk
                        ),
                }
            )


# ------------------------------------------------------------
# 6. Pair-matched model differences
#
# Positive = PI05 response - SmolVLA response.
# ------------------------------------------------------------

feature_lookup = {}

for row in pair_features:
    key = (
        row["pair_index"],
        row["action_name"],
        row["model"],
    )
    feature_lookup[key] = row


difference_rows = []

for source in stable_rows:

    pair_index = int(
        source["pair_index"]
    )

    position = source[
        "position_id"
    ]

    winner = (
        "pi05"
        if position == "x_m005"
        else "smolvla"
    )

    loser = (
        "smolvla"
        if winner == "pi05"
        else "pi05"
    )

    for action in ACTIONS:

        smol = feature_lookup[
            (
                pair_index,
                action,
                "smolvla",
            )
        ]

        pi = feature_lookup[
            (
                pair_index,
                action,
                "pi05",
            )
        ]

        winner_row = (
            pi
            if winner == "pi05"
            else smol
        )

        loser_row = (
            smol
            if loser == "smolvla"
            else pi
        )

        difference_rows.append(
            {
                "pair_index":
                    pair_index,
                "position_id":
                    position,
                "variation_id":
                    source["variation_id"],
                "noise_seed":
                    int(source["noise_seed"]),
                "action_name":
                    action,
                "stable_winner_model":
                    winner,
                "stable_loser_model":
                    loser,
                "smolvla_chunk_mean_response":
                    smol[
                        "chunk_mean_response"
                    ],
                "pi05_chunk_mean_response":
                    pi[
                        "chunk_mean_response"
                    ],
                "pi05_minus_smolvla_chunk_mean":
                    (
                        pi[
                            "chunk_mean_response"
                        ]
                        - smol[
                            "chunk_mean_response"
                        ]
                    ),
                "smolvla_chunk_abs_mean":
                    smol[
                        "chunk_abs_mean_response"
                    ],
                "pi05_chunk_abs_mean":
                    pi[
                        "chunk_abs_mean_response"
                    ],
                "winner_chunk_abs_mean":
                    winner_row[
                        "chunk_abs_mean_response"
                    ],
                "loser_chunk_abs_mean":
                    loser_row[
                        "chunk_abs_mean_response"
                    ],
                "winner_minus_loser_abs_response":
                    (
                        winner_row[
                            "chunk_abs_mean_response"
                        ]
                        - loser_row[
                            "chunk_abs_mean_response"
                        ]
                    ),
            }
        )


# ------------------------------------------------------------
# 7. Difference summary
# ------------------------------------------------------------

difference_summary = []

for position in POSITIONS:

    for action in ACTIONS:

        rows = [
            row
            for row in difference_rows
            if (
                row["position_id"] == position
                and row["action_name"] == action
            )
        ]

        model_diff = [
            row[
                "pi05_minus_smolvla_chunk_mean"
            ]
            for row in rows
        ]

        winner_mag_diff = [
            row[
                "winner_minus_loser_abs_response"
            ]
            for row in rows
        ]

        difference_summary.append(
            {
                "position_id":
                    position,
                "action_name":
                    action,
                "stable_pair_units":
                    len(rows),
                "pi05_minus_smolvla_chunk_mean_mean":
                    mean(model_diff),
                "pi05_minus_smolvla_chunk_mean_median":
                    median(model_diff),
                "response_error_rmse":
                    math.sqrt(
                        mean(
                            value * value
                            for value in model_diff
                        )
                    ),
                "response_error_mae":
                    mean(
                        abs(value)
                        for value in model_diff
                    ),
                "winner_minus_loser_abs_response_mean":
                    mean(
                        winner_mag_diff
                    ),
                "winner_has_larger_abs_response_count":
                    sum(
                        value > 0
                        for value in winner_mag_diff
                    ),
                "loser_has_larger_abs_response_count":
                    sum(
                        value < 0
                        for value in winner_mag_diff
                    ),
            }
        )


# ------------------------------------------------------------
# 8. Write only after all validation passes
# ------------------------------------------------------------

OUT.mkdir(
    parents=True,
    exist_ok=False,
)

write_csv(
    OUT / "stable_action_response_rows.csv",
    list(joined[0].keys()),
    joined,
)

write_csv(
    OUT / "stable_pair_response_features.csv",
    list(pair_features[0].keys()),
    pair_features,
)

write_csv(
    OUT / "stable_joint_response_summary.csv",
    list(summary_rows[0].keys()),
    summary_rows,
)

write_csv(
    OUT / "stable_pair_model_differences.csv",
    list(difference_rows[0].keys()),
    difference_rows,
)

write_csv(
    OUT / "stable_model_difference_summary.csv",
    list(difference_summary[0].keys()),
    difference_summary,
)


# ------------------------------------------------------------
# 9. Compact summary
# ------------------------------------------------------------

summary = {
    "analysis_id":
        "stable_pair_action_response_v1",

    "analysis_type":
        "read_only_post_hoc_mechanistic_characterization",

    "new_rollouts":
        0,

    "confirmatory_inference":
        False,

    "p_values":
        False,

    "stable_pair_count":
        35,

    "stable_pair_counts": {
        "x_m005":
            14,
        "x_p005":
            21,
    },

    "joined_action_response_rows":
        len(joined),

    "primary_action_representation":
        "postprocessed physical action",

    "action_steps":
        50,

    "action_dimensions":
        6,

    "stable_winner": {
        "x_m005":
            "pi05",
        "x_p005":
            "smolvla",
    },

    "interpretation_limits": [
        (
            "The 35 conditions were selected using "
            "observed replay-stable model outcomes."
        ),
        (
            "Action response is an initial-chunk "
            "mechanistic descriptor, not a causal "
            "explanation of closed-loop success."
        ),
        (
            "A larger response magnitude is not "
            "assumed to be better."
        ),
        (
            "Joint-space response signs are not "
            "interpreted directly as Cartesian "
            "correction direction."
        ),
        (
            "No new rollout or inferential test "
            "is introduced."
        ),
    ],
}

(
    OUT / "summary.json"
).write_text(
    json.dumps(
        summary,
        indent=2,
        ensure_ascii=False,
    )
    + "\n",
    encoding="utf-8",
)


with (
    OUT / "source_inputs.sha256"
).open(
    "w",
    encoding="utf-8",
) as f:

    for path in [
        STABLE,
        RESPONSE,
    ]:
        f.write(
            f"{sha256(path)}  "
            f"{path.relative_to(ROOT)}\n"
        )


# ------------------------------------------------------------
# 10. Console report
# ------------------------------------------------------------

print(
    "=== JOIN VALIDATION ==="
)
print(
    "stable pairs:",
    len(stable_rows),
)
print(
    "joined action-response rows:",
    len(joined),
)
print(
    "expected:",
    EXPECTED,
)

print()
print(
    "=== STABLE JOINT RESPONSE SUMMARY ==="
)

for row in summary_rows:
    print(
        f"{row['position_id']:7s} "
        f"{row['model']:8s} "
        f"{row['action_name']:14s} "
        f"n={row['stable_pair_units']:2d} "
        f"first="
        f"{row['first_step_mean']:+.6f} "
        f"chunk="
        f"{row['chunk_mean_response_mean']:+.6f} "
        f"abs="
        f"{row['chunk_abs_mean_response_mean']:.6f} "
        f"sign(+/-/0)="
        f"{row['pair_positive_chunk_mean_count']}/"
        f"{row['pair_negative_chunk_mean_count']}/"
        f"{row['pair_near_zero_chunk_mean_count']}"
    )

print()
print(
    "=== STABLE WINNER VS LOSER RESPONSE MAGNITUDE ==="
)

for row in difference_summary:
    print(
        f"{row['position_id']:7s} "
        f"{row['action_name']:14s} "
        f"winner-loser |R|="
        f"{row['winner_minus_loser_abs_response_mean']:+.6f} "
        f"winner_larger="
        f"{row['winner_has_larger_abs_response_count']}/"
        f"{row['stable_pair_units']} "
        f"loser_larger="
        f"{row['loser_has_larger_abs_response_count']}/"
        f"{row['stable_pair_units']}"
    )

print()
print(
    "STABLE PAIR ACTION RESPONSE V1 "
    "READ-ONLY ANALYSIS PASSED"
)
