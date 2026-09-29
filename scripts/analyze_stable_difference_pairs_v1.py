#!/usr/bin/env python3

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median


ROOT = Path.cwd()

MANIFEST = (
    ROOT
    / "configs/evaluation/"
      "closed_loop_replay_stability_v1_trials.csv"
)

REPLAY_ROOT = (
    ROOT
    / "results/"
      "closed_loop_replay_stability_v1"
)

PAIR_STABILITY = (
    REPLAY_ROOT
    / "analysis/pair_stability.csv"
)

PAIR_RELATION = (
    REPLAY_ROOT
    / "analysis/pair_replicate_relation.csv"
)

FORMAL_ROOT = (
    REPLAY_ROOT
    / "formal"
)

OUT = (
    REPLAY_ROOT
    / "stable_pair_characterization_v1"
)

MODELS = ["smolvla", "pi05"]
POSITIONS = ["x_m005", "x_p005"]
REPLICATES = [1, 2, 3]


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


def file_sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def values_float(rows, field):
    return [
        float(row[field])
        for row in rows
    ]


def values_int(rows, field):
    return [
        int(row[field])
        for row in rows
    ]


# ============================================================
# 1. Load frozen 50-pair replay-stability classification
# ============================================================

pair_stability_rows = read_csv(
    PAIR_STABILITY
)

if len(pair_stability_rows) != 50:
    raise RuntimeError(
        "Expected 50 selected pair rows, "
        f"got {len(pair_stability_rows)}"
    )


stable_keys = set()

for row in pair_stability_rows:

    if int(
        row[
            "retained_original_discordance_all_three"
        ]
    ) == 1:

        stable_keys.add(
            (
                int(row["pair_index"]),
                row["position_id"],
            )
        )


stable_counts = Counter(
    position
    for _, position
    in stable_keys
)

expected_stable = {
    "x_m005": 14,
    "x_p005": 21,
}

if dict(stable_counts) != expected_stable:
    raise RuntimeError(
        "Unexpected stable-pair counts: "
        f"{dict(stable_counts)}"
    )

if len(stable_keys) != 35:
    raise RuntimeError(
        "Expected 35 stable pairs"
    )


# ============================================================
# 2. Recover canonical condition metadata from frozen manifest
# ============================================================

manifest_rows = read_csv(MANIFEST)

if len(manifest_rows) != 300:
    raise RuntimeError(
        "Expected 300 manifest rows"
    )


pair_conditions = {}

for row in manifest_rows:

    pair_index = int(
        row["pair_index"]
    )

    condition = {
        "pair_index":
            pair_index,
        "position_id":
            row["position_id"],
        "object_x_m":
            float(row["object_x_m"]),
        "object_y_m":
            float(row["object_y_m"]),
        "variation_id":
            row["variation_id"],
        "noise_seed":
            int(row["noise_seed"]),
        "frozen_group":
            row["frozen_group"],
        "frozen_smolvla_success":
            int(
                row[
                    "frozen_smolvla_success"
                ]
            ),
        "frozen_pi05_success":
            int(
                row[
                    "frozen_pi05_success"
                ]
            ),
    }

    previous = pair_conditions.get(
        pair_index
    )

    if previous is None:
        pair_conditions[
            pair_index
        ] = condition

    elif previous != condition:
        raise RuntimeError(
            "Condition metadata changed "
            f"within pair {pair_index}"
        )


if len(pair_conditions) != 50:
    raise RuntimeError(
        "Expected 50 canonical conditions"
    )


# ============================================================
# 3. Load per-replicate pair relations
# ============================================================

relation_rows = read_csv(
    PAIR_RELATION
)

if len(relation_rows) != 150:
    raise RuntimeError(
        "Expected 150 pair-replicate relations"
    )


relations = defaultdict(dict)

for row in relation_rows:

    key = (
        int(row["pair_index"]),
        row["position_id"],
    )

    relations[key][
        int(row["replicate_id"])
    ] = row["relation"]


# ============================================================
# 4. Construct exact stable 35-pair table in memory
# ============================================================

stable_pair_rows = []

for pair_index, position in sorted(
    stable_keys
):

    condition = pair_conditions[
        pair_index
    ]

    if (
        condition["position_id"]
        != position
    ):
        raise RuntimeError(
            f"Position mismatch pair {pair_index}"
        )

    rel = relations[
        (pair_index, position)
    ]

    if set(rel) != {1, 2, 3}:
        raise RuntimeError(
            f"Missing replicate relation "
            f"for pair {pair_index}"
        )

    if not all(
        rel[r]
        == "retained_original_discordance"
        for r in REPLICATES
    ):
        raise RuntimeError(
            f"Pair {pair_index} "
            "does not satisfy stable definition"
        )

    stable_pair_rows.append(
        {
            **condition,
            "replicate_1_relation":
                rel[1],
            "replicate_2_relation":
                rel[2],
            "replicate_3_relation":
                rel[3],
        }
    )


# ============================================================
# 5. Variation and seed concentration
#
# Denominator is the already-selected 50 discordant pairs.
# This is descriptive, not population inference.
# ============================================================

selected_conditions = list(
    pair_conditions.values()
)

variation_rows = []

variations = sorted(
    {
        row["variation_id"]
        for row in selected_conditions
    },
    key=lambda x: int(x[1:]),
)

for position in POSITIONS:

    for variation in variations:

        selected = [
            row
            for row in selected_conditions
            if (
                row["position_id"]
                == position
                and row["variation_id"]
                == variation
            )
        ]

        if not selected:
            continue

        stable = [
            row
            for row in stable_pair_rows
            if (
                row["position_id"]
                == position
                and row["variation_id"]
                == variation
            )
        ]

        variation_rows.append(
            {
                "position_id":
                    position,
                "variation_id":
                    variation,
                "selected_pair_count":
                    len(selected),
                "stable_pair_count":
                    len(stable),
                "stable_fraction_within_selected":
                    len(stable)
                    / len(selected),
            }
        )


seed_rows = []

seeds = sorted(
    {
        int(row["noise_seed"])
        for row in selected_conditions
    }
)

for position in POSITIONS:

    for seed in seeds:

        selected = [
            row
            for row in selected_conditions
            if (
                row["position_id"]
                == position
                and int(
                    row["noise_seed"]
                ) == seed
            )
        ]

        if not selected:
            continue

        stable = [
            row
            for row in stable_pair_rows
            if (
                row["position_id"]
                == position
                and int(
                    row["noise_seed"]
                ) == seed
            )
        ]

        seed_rows.append(
            {
                "position_id":
                    position,
                "noise_seed":
                    seed,
                "selected_pair_count":
                    len(selected),
                "stable_pair_count":
                    len(stable),
                "stable_fraction_within_selected":
                    len(stable)
                    / len(selected),
            }
        )


# ============================================================
# 6. Load all 300 already-frozen formal rollout rows
# ============================================================

formal_rows = []
formal_paths = []

for replicate in REPLICATES:

    for model in MODELS:

        path = (
            FORMAL_ROOT
            / model
            / f"replicate_{replicate}"
            / "trial_summary.csv"
        )

        formal_paths.append(path)

        rows = read_csv(path)

        if len(rows) != 50:
            raise RuntimeError(
                f"{path}: expected 50 rows"
            )

        for row in rows:

            pair_index = int(
                row["pair_index"]
            )

            condition = pair_conditions[
                pair_index
            ]

            position = condition[
                "position_id"
            ]

            row = dict(row)

            row["model"] = model
            row["replicate_id"] = replicate
            row["position_id"] = position

            row["stable_pair"] = int(
                (
                    pair_index,
                    position,
                )
                in stable_keys
            )

            formal_rows.append(row)


if len(formal_rows) != 300:
    raise RuntimeError(
        "Expected exactly 300 formal rows"
    )


stable_rollouts = [
    row
    for row in formal_rows
    if int(row["stable_pair"]) == 1
]

if len(stable_rollouts) != 210:
    raise RuntimeError(
        "Expected 35 pairs x 2 models "
        "x 3 replicates = 210 rows, "
        f"got {len(stable_rollouts)}"
    )


# Validate the stable winner/loser relation exactly.
for row in stable_rollouts:

    success = int(row["success"])
    position = row["position_id"]
    model = row["model"]

    if position == "x_m005":
        expected = (
            0
            if model == "smolvla"
            else 1
        )

    elif position == "x_p005":
        expected = (
            1
            if model == "smolvla"
            else 0
        )

    else:
        raise RuntimeError(position)

    if success != expected:
        raise RuntimeError(
            "Stable-set validation failed: "
            f"pair={row['pair_index']} "
            f"rep={row['replicate_id']} "
            f"model={model}"
        )


# ============================================================
# 7. Stable-set rollout metric summary
# ============================================================

required_metric_fields = [
    "success",
    "success_frame",
    "final_lift_m",
    "max_lift_m",
    "maximum_hold_frames",
    "total_clipped_values",
    "max_clip_delta",
]

for field in required_metric_fields:
    if field not in stable_rollouts[0]:
        raise RuntimeError(
            f"Missing metric column: {field}"
        )


metric_rows = []

for position in POSITIONS:

    for model in MODELS:

        rows = [
            row
            for row in stable_rollouts
            if (
                row["position_id"]
                == position
                and row["model"]
                == model
            )
        ]

        expected_n = (
            42
            if position == "x_m005"
            else 63
        )

        if len(rows) != expected_n:
            raise RuntimeError(
                f"{position}/{model}: "
                f"expected {expected_n} rows, "
                f"got {len(rows)}"
            )

        successes = [
            row
            for row in rows
            if int(row["success"]) == 1
        ]

        success_frames = [
            int(row["success_frame"])
            for row in successes
            if row["success_frame"].strip()
        ]

        final_lift_mm = [
            x * 1000.0
            for x in values_float(
                rows,
                "final_lift_m",
            )
        ]

        max_lift_mm = [
            x * 1000.0
            for x in values_float(
                rows,
                "max_lift_m",
            )
        ]

        hold_frames = values_int(
            rows,
            "maximum_hold_frames",
        )

        clipped = values_int(
            rows,
            "total_clipped_values",
        )

        max_clip_delta = values_float(
            rows,
            "max_clip_delta",
        )

        metric_rows.append(
            {
                "position_id":
                    position,
                "model":
                    model,
                "n_rollouts":
                    len(rows),
                "success_count":
                    len(successes),
                "success_rate":
                    len(successes)
                    / len(rows),
                "success_frame_mean_success_only":
                    (
                        mean(success_frames)
                        if success_frames
                        else ""
                    ),
                "success_frame_median_success_only":
                    (
                        median(success_frames)
                        if success_frames
                        else ""
                    ),
                "final_lift_mm_mean":
                    mean(final_lift_mm),
                "final_lift_mm_median":
                    median(final_lift_mm),
                "max_lift_mm_mean":
                    mean(max_lift_mm),
                "max_lift_mm_median":
                    median(max_lift_mm),
                "hold_frames_mean":
                    mean(hold_frames),
                "hold_frames_median":
                    median(hold_frames),
                "total_clipped_values_mean":
                    mean(clipped),
                "total_clipped_values_median":
                    median(clipped),
                "max_clip_delta_mean":
                    mean(max_clip_delta),
                "max_clip_delta_max":
                    max(max_clip_delta),
            }
        )


# ============================================================
# 8. Per-action clipping
# ============================================================

clip_count_columns = sorted(
    key
    for key in stable_rollouts[0]
    if key.startswith("clip_count_")
)

action_clip_rows = []

for position in POSITIONS:

    for model in MODELS:

        rows = [
            row
            for row in stable_rollouts
            if (
                row["position_id"]
                == position
                and row["model"]
                == model
            )
        ]

        for count_column in (
            clip_count_columns
        ):

            action = count_column[
                len("clip_count_"):
            ]

            max_column = (
                "max_clip_" + action
            )

            counts = [
                int(row[count_column])
                for row in rows
            ]

            if max_column in rows[0]:
                deltas = [
                    float(row[max_column])
                    for row in rows
                ]
            else:
                deltas = []

            action_clip_rows.append(
                {
                    "position_id":
                        position,
                    "model":
                        model,
                    "action_name":
                        action,
                    "n_rollouts":
                        len(rows),
                    "trials_with_any_clip":
                        sum(
                            value > 0
                            for value in counts
                        ),
                    "fraction_trials_with_any_clip":
                        sum(
                            value > 0
                            for value in counts
                        )
                        / len(rows),
                    "total_clip_count":
                        sum(counts),
                    "mean_clip_count_per_rollout":
                        mean(counts),
                    "max_observed_clip_delta":
                        (
                            max(deltas)
                            if deltas
                            else ""
                        ),
                }
            )


# ============================================================
# 9. Only now create output directory and write files
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=False,
)


write_csv(
    OUT / "stable_pairs.csv",
    list(
        stable_pair_rows[0].keys()
    ),
    stable_pair_rows,
)


write_csv(
    OUT
    / "stable_distribution_by_variation.csv",
    list(
        variation_rows[0].keys()
    ),
    variation_rows,
)


write_csv(
    OUT
    / "stable_distribution_by_seed.csv",
    list(
        seed_rows[0].keys()
    ),
    seed_rows,
)


rollout_fields = [
    "replicate_id",
    "pair_index",
    "position_id",
    "model",
    "variation_id",
    "noise_seed",
    "success",
    "success_frame",
    "final_lift_m",
    "max_lift_m",
    "maximum_hold_frames",
    "total_clipped_values",
    "max_clip_delta",
]

write_csv(
    OUT
    / "stable_pair_rollout_metrics.csv",
    rollout_fields,
    [
        {
            field: row[field]
            for field in rollout_fields
        }
        for row in stable_rollouts
    ],
)


write_csv(
    OUT
    / "stable_model_metric_summary.csv",
    list(metric_rows[0].keys()),
    metric_rows,
)


if action_clip_rows:

    write_csv(
        OUT
        / "stable_action_clip_summary.csv",
        list(
            action_clip_rows[0].keys()
        ),
        action_clip_rows,
    )


# ============================================================
# 10. Summary JSON
# ============================================================

def metric(position, model):
    return next(
        row
        for row in metric_rows
        if (
            row["position_id"]
            == position
            and row["model"]
            == model
        )
    )


summary = {
    "analysis_id":
        "stable_difference_pairs_v1",

    "analysis_type":
        "read_only_post_hoc_characterization",

    "new_rollouts":
        0,

    "confirmatory_inference":
        False,

    "p_values":
        False,

    "source_result_tag":
        "closed-loop-replay-stability-v1-results",

    "stable_pair_definition":
        (
            "A previously discordant Local XY pair "
            "whose original model-specific discordance "
            "was retained in all three fresh-process "
            "Replay Stability v1 replicates."
        ),

    "stable_pair_count":
        35,

    "stable_pair_counts_by_position":
        expected_stable,

    "stable_rollout_count":
        210,

    "stable_model_metrics": {
        "x_m005": {
            "smolvla":
                metric(
                    "x_m005",
                    "smolvla",
                ),
            "pi05":
                metric(
                    "x_m005",
                    "pi05",
                ),
        },
        "x_p005": {
            "smolvla":
                metric(
                    "x_p005",
                    "smolvla",
                ),
            "pi05":
                metric(
                    "x_p005",
                    "pi05",
                ),
        },
    },

    "interpretation_limits": [
        (
            "This 35-pair set is selected using "
            "observed outcomes and does not represent "
            "all Local XY conditions."
        ),
        (
            "Variation, seed, lift, hold, and clipping "
            "patterns are descriptive associations, "
            "not causal explanations."
        ),
        (
            "No new rollout, p-value, confidence "
            "interval, or confirmatory test is added."
        ),
    ],

    "next_step":
        (
            "Join these stable pair identifiers to "
            "the already-frozen x-axis Action "
            "Response v1 outputs."
        ),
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


# ============================================================
# 11. Hash every frozen source input used
# ============================================================

source_paths = [
    MANIFEST,
    PAIR_STABILITY,
    PAIR_RELATION,
    *formal_paths,
]

with (
    OUT / "source_inputs.sha256"
).open(
    "w",
    encoding="utf-8",
) as f:

    for path in source_paths:
        f.write(
            f"{file_sha256(path)}  "
            f"{path.relative_to(ROOT)}\n"
        )


# ============================================================
# 12. Console report
# ============================================================

print("=== STABLE PAIR SET ===")
print(
    f"total stable pairs: "
    f"{len(stable_pair_rows)}"
)
print(
    f"x_m005: "
    f"{stable_counts['x_m005']}"
)
print(
    f"x_p005: "
    f"{stable_counts['x_p005']}"
)


print()
print(
    "=== STABLE-ONLY MODEL METRICS ==="
)

for row in metric_rows:
    print(
        f"{row['position_id']:7s} "
        f"{row['model']:8s} "
        f"n={row['n_rollouts']:2d} "
        f"success="
        f"{row['success_count']:2d}/"
        f"{row['n_rollouts']:2d} "
        f"max_lift_mean="
        f"{row['max_lift_mm_mean']:.1f}mm "
        f"final_lift_mean="
        f"{row['final_lift_mm_mean']:.1f}mm "
        f"hold_mean="
        f"{row['hold_frames_mean']:.1f} "
        f"clips_mean="
        f"{row['total_clipped_values_mean']:.1f}"
    )


print()
print(
    "=== VARIATION CONCENTRATION ==="
)

for row in variation_rows:
    print(
        f"{row['position_id']:7s} "
        f"{row['variation_id']:4s} "
        f"stable="
        f"{row['stable_pair_count']}/"
        f"{row['selected_pair_count']} "
        f"fraction="
        f"{row['stable_fraction_within_selected']:.3f}"
    )


print()
print(
    "=== SEED CONCENTRATION ==="
)

for row in seed_rows:
    print(
        f"{row['position_id']:7s} "
        f"seed={row['noise_seed']} "
        f"stable="
        f"{row['stable_pair_count']}/"
        f"{row['selected_pair_count']} "
        f"fraction="
        f"{row['stable_fraction_within_selected']:.3f}"
    )


print()
print(
    "=== ACTION CLIPPING "
    "WITH NONZERO TRIAL FRACTION ==="
)

if not action_clip_rows:
    print(
        "No per-action clipping columns found."
    )

for row in action_clip_rows:

    if (
        row[
            "trials_with_any_clip"
        ] > 0
    ):
        delta = (
            row[
                "max_observed_clip_delta"
            ]
        )

        delta_text = (
            f"{delta:.6f}"
            if delta != ""
            else "NA"
        )

        print(
            f"{row['position_id']:7s} "
            f"{row['model']:8s} "
            f"{row['action_name']:24s} "
            f"trials_with_clip="
            f"{row['trials_with_any_clip']}/"
            f"{row['n_rollouts']} "
            f"mean_count="
            f"{row['mean_clip_count_per_rollout']:.2f} "
            f"max_delta="
            f"{delta_text}"
        )


print()
print(
    "STABLE DIFFERENCE PAIRS V1 "
    "READ-ONLY CHARACTERIZATION PASSED"
)
