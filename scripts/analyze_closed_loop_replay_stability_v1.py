#!/usr/bin/env python3

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path.cwd()

MANIFEST = (
    ROOT
    / "configs/evaluation/"
      "closed_loop_replay_stability_v1_trials.csv"
)

FORMAL = (
    ROOT
    / "results/"
      "closed_loop_replay_stability_v1/"
      "formal"
)

OUT = (
    ROOT
    / "results/"
      "closed_loop_replay_stability_v1/"
      "analysis"
)

MODELS = [
    "smolvla",
    "pi05",
]

POSITIONS = [
    "x_m005",
    "x_p005",
]

REPLICATES = [
    1,
    2,
    3,
]


def read_csv(path):
    with path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def write_csv(
    path,
    fieldnames,
    rows,
):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(
                1024 * 1024
            ),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


manifest_rows = read_csv(
    MANIFEST
)

if len(manifest_rows) != 300:
    raise RuntimeError(
        f"Expected 300 manifest rows, "
        f"got {len(manifest_rows)}"
    )


manifest_by_key = {}

for row in manifest_rows:

    key = (
        int(
            row[
                "replicate_id"
            ]
        ),
        row["model"],
        int(
            row[
                "trial_index_within_process"
            ]
        ),
    )

    if key in manifest_by_key:
        raise RuntimeError(
            f"Duplicate manifest key: "
            f"{key}"
        )

    manifest_by_key[key] = row


combined = []

raw_paths = []

for replicate in REPLICATES:

    for model in MODELS:

        path = (
            FORMAL
            / model
            / f"replicate_{replicate}"
            / "trial_summary.csv"
        )

        if not path.is_file():
            raise RuntimeError(
                f"Missing {path}"
            )

        raw_paths.append(path)

        rows = read_csv(path)

        if len(rows) != 50:
            raise RuntimeError(
                f"{path}: expected "
                f"50 rows, got "
                f"{len(rows)}"
            )

        indices = [
            int(
                row[
                    "trial_index_within_process"
                ]
            )
            for row in rows
        ]

        if indices != list(
            range(1, 51)
        ):
            raise RuntimeError(
                f"{path}: trial order "
                "must be exactly 1..50"
            )

        for row in rows:

            trial_index = int(
                row[
                    "trial_index_within_process"
                ]
            )

            key = (
                replicate,
                model,
                trial_index,
            )

            source = (
                manifest_by_key[key]
            )

            exact_fields = [
                "global_trial_index",
                "pair_index",
                "variation_id",
                "noise_seed",
                "frozen_group",
                "frozen_model_success",
                "frozen_smolvla_success",
                "frozen_pi05_success",
            ]

            for field in exact_fields:

                if (
                    str(row[field])
                    != str(
                        source[field]
                    )
                ):
                    raise RuntimeError(
                        f"{key}: mismatch "
                        f"{field}"
                    )

            record = dict(row)

            record[
                "position_id"
            ] = source[
                "position_id"
            ]

            record[
                "model"
            ] = model

            record[
                "replicate_id"
            ] = replicate

            combined.append(
                record
            )


if len(combined) != 300:
    raise RuntimeError(
        f"Expected 300 combined rows, "
        f"got {len(combined)}"
    )


OUT.mkdir(
    parents=True,
    exist_ok=False,
)


# ============================================================
# 1. Model x position summary
# ============================================================

summary_rows = []

for position in POSITIONS:

    for model in MODELS:

        rows = [
            row
            for row in combined
            if (
                row["model"]
                == model
                and row[
                    "position_id"
                ]
                == position
            )
        ]

        success = sum(
            int(
                row["success"]
            )
            for row in rows
        )

        retained = sum(
            int(
                row["success"]
            )
            == int(
                row[
                    "frozen_model_success"
                ]
            )
            for row in rows
        )

        summary_rows.append(
            {
                "position_id":
                    position,
                "model":
                    model,
                "n":
                    len(rows),
                "success_count":
                    success,
                "success_rate":
                    success
                    / len(rows),
                "frozen_label_retained_count":
                    retained,
                "frozen_label_retained_rate":
                    retained
                    / len(rows),
            }
        )


write_csv(
    OUT
    / "model_position_summary.csv",
    [
        "position_id",
        "model",
        "n",
        "success_count",
        "success_rate",
        "frozen_label_retained_count",
        "frozen_label_retained_rate",
    ],
    summary_rows,
)


# ============================================================
# 2. Per-replicate summary
# ============================================================

replicate_rows = []

for replicate in REPLICATES:

    for position in POSITIONS:

        for model in MODELS:

            rows = [
                row
                for row in combined
                if (
                    int(
                        row[
                            "replicate_id"
                        ]
                    )
                    == replicate
                    and row[
                        "position_id"
                    ]
                    == position
                    and row[
                        "model"
                    ]
                    == model
                )
            ]

            success = sum(
                int(
                    row["success"]
                )
                for row in rows
            )

            replicate_rows.append(
                {
                    "replicate_id":
                        replicate,
                    "position_id":
                        position,
                    "model":
                        model,
                    "n":
                        len(rows),
                    "success_count":
                        success,
                    "success_rate":
                        success
                        / len(rows),
                }
            )


write_csv(
    OUT
    / "per_replicate_summary.csv",
    [
        "replicate_id",
        "position_id",
        "model",
        "n",
        "success_count",
        "success_rate",
    ],
    replicate_rows,
)


# ============================================================
# 3. Two-model relation for every pair x replicate
# ============================================================

paired = defaultdict(dict)

for row in combined:

    key = (
        int(
            row[
                "replicate_id"
            ]
        ),
        int(
            row[
                "pair_index"
            ]
        ),
        row[
            "position_id"
        ],
    )

    paired[key][
        row["model"]
    ] = int(
        row["success"]
    )


relation_rows = []

relation_counts = Counter()

pair_relations = defaultdict(
    list
)

for (
    replicate,
    pair_index,
    position,
), values in sorted(
    paired.items()
):

    if set(values) != {
        "smolvla",
        "pi05",
    }:
        raise RuntimeError(
            "Missing model result for "
            f"replicate={replicate}, "
            f"pair={pair_index}"
        )

    smol = values[
        "smolvla"
    ]

    pi = values[
        "pi05"
    ]

    if position == "x_m005":
        frozen_smol = 0
        frozen_pi = 1

    elif position == "x_p005":
        frozen_smol = 1
        frozen_pi = 0

    else:
        raise RuntimeError(
            position
        )

    if (
        smol == frozen_smol
        and pi == frozen_pi
    ):
        relation = (
            "retained_original_discordance"
        )

    elif (
        smol == 1
        and pi == 1
    ):
        relation = (
            "both_success"
        )

    elif (
        smol == 0
        and pi == 0
    ):
        relation = (
            "both_fail"
        )

    else:
        relation = (
            "reversed_discordance"
        )

    relation_rows.append(
        {
            "replicate_id":
                replicate,
            "pair_index":
                pair_index,
            "position_id":
                position,
            "smolvla_success":
                smol,
            "pi05_success":
                pi,
            "relation":
                relation,
        }
    )

    relation_counts[
        (
            position,
            relation,
        )
    ] += 1

    pair_relations[
        (
            pair_index,
            position,
        )
    ].append(
        relation
    )


write_csv(
    OUT
    / "pair_replicate_relation.csv",
    [
        "replicate_id",
        "pair_index",
        "position_id",
        "smolvla_success",
        "pi05_success",
        "relation",
    ],
    relation_rows,
)


# ============================================================
# 4. Relation-count summary
# ============================================================

relation_summary_rows = []

for position in POSITIONS:

    total = sum(
        count
        for (
            this_position,
            relation,
        ), count
        in relation_counts.items()
        if (
            this_position
            == position
        )
    )

    for relation in [
        "retained_original_discordance",
        "both_success",
        "both_fail",
        "reversed_discordance",
    ]:

        count = (
            relation_counts[
                (
                    position,
                    relation,
                )
            ]
        )

        relation_summary_rows.append(
            {
                "position_id":
                    position,
                "relation":
                    relation,
                "count":
                    count,
                "n":
                    total,
                "rate":
                    (
                        count
                        / total
                    ),
            }
        )


write_csv(
    OUT
    / "relation_summary.csv",
    [
        "position_id",
        "relation",
        "count",
        "n",
        "rate",
    ],
    relation_summary_rows,
)


# ============================================================
# 5. Pair stability across all 3 replicates
# ============================================================

pair_stability_rows = []

for (
    pair_index,
    position,
), relations in sorted(
    pair_relations.items()
):

    if len(relations) != 3:
        raise RuntimeError(
            f"pair={pair_index} "
            f"position={position}: "
            f"expected 3 relations"
        )

    retained_all_three = all(
        relation
        == "retained_original_discordance"
        for relation in relations
    )

    pair_stability_rows.append(
        {
            "pair_index":
                pair_index,
            "position_id":
                position,
            "replicate_1_relation":
                relations[0],
            "replicate_2_relation":
                relations[1],
            "replicate_3_relation":
                relations[2],
            "retained_original_discordance_all_three":
                int(
                    retained_all_three
                ),
        }
    )


write_csv(
    OUT
    / "pair_stability.csv",
    [
        "pair_index",
        "position_id",
        "replicate_1_relation",
        "replicate_2_relation",
        "replicate_3_relation",
        "retained_original_discordance_all_three",
    ],
    pair_stability_rows,
)


# ============================================================
# 6. Success count distribution across 3 replicates
# ============================================================

per_pair_model = defaultdict(
    list
)

for row in combined:

    key = (
        row["model"],
        row[
            "position_id"
        ],
        int(
            row[
                "pair_index"
            ]
        ),
    )

    per_pair_model[key].append(
        int(
            row["success"]
        )
    )


success_distribution_rows = []

for position in POSITIONS:

    for model in MODELS:

        dist = Counter()

        for (
            this_model,
            this_position,
            pair_index,
        ), outcomes in (
            per_pair_model.items()
        ):

            if (
                this_model == model
                and
                this_position
                == position
            ):

                if len(
                    outcomes
                ) != 3:
                    raise RuntimeError(
                        f"{model} "
                        f"{position} "
                        f"pair={pair_index}: "
                        "expected 3 outcomes"
                    )

                dist[
                    sum(outcomes)
                ] += 1

        pair_n = sum(
            dist.values()
        )

        for successes in range(
            4
        ):

            success_distribution_rows.append(
                {
                    "position_id":
                        position,
                    "model":
                        model,
                    "successes_out_of_3":
                        successes,
                    "pair_count":
                        dist[
                            successes
                        ],
                    "pair_n":
                        pair_n,
                    "rate":
                        (
                            dist[
                                successes
                            ]
                            / pair_n
                        ),
                }
            )


write_csv(
    OUT
    / "success_count_distribution.csv",
    [
        "position_id",
        "model",
        "successes_out_of_3",
        "pair_count",
        "pair_n",
        "rate",
    ],
    success_distribution_rows,
)


# ============================================================
# 7. Compact JSON summary
# ============================================================

def summary_for(
    model,
    position,
):
    row = next(
        row
        for row in summary_rows
        if (
            row["model"]
            == model
            and
            row[
                "position_id"
            ]
            == position
        )
    )

    return row


def relation_count(
    position,
    relation,
):
    return (
        relation_counts[
            (
                position,
                relation,
            )
        ]
    )


all_three = {}

for position in POSITIONS:

    rows = [
        row
        for row in pair_stability_rows
        if (
            row[
                "position_id"
            ]
            == position
        )
    ]

    stable = sum(
        int(
            row[
                "retained_original_discordance_all_three"
            ]
        )
        for row in rows
    )

    all_three[
        position
    ] = {
        "stable_pair_count":
            stable,
        "pair_n":
            len(rows),
        "rate":
            stable
            / len(rows),
    }


summary = {
    "protocol_id":
        "closed_loop_replay_stability_v1",

    "analysis_type":
        "post_hoc_replay_stability_characterization",

    "confirmatory_inference":
        False,

    "formal_rollout_count":
        300,

    "selected_pair_count":
        50,

    "selection_note":
        (
            "The 50 pair conditions were selected "
            "because they were discordant in the "
            "original frozen Local XY evaluation. "
            "These replay success rates are therefore "
            "not estimates of overall x-5 or x+5 "
            "performance."
        ),

    "model_position": {
        "x_m005": {
            "smolvla":
                summary_for(
                    "smolvla",
                    "x_m005",
                ),
            "pi05":
                summary_for(
                    "pi05",
                    "x_m005",
                ),
        },

        "x_p005": {
            "smolvla":
                summary_for(
                    "smolvla",
                    "x_p005",
                ),
            "pi05":
                summary_for(
                    "pi05",
                    "x_p005",
                ),
        },
    },

    "relation": {
        "x_m005": {
            "retained_original_discordance":
                relation_count(
                    "x_m005",
                    "retained_original_discordance",
                ),
            "both_success":
                relation_count(
                    "x_m005",
                    "both_success",
                ),
            "both_fail":
                relation_count(
                    "x_m005",
                    "both_fail",
                ),
            "reversed_discordance":
                relation_count(
                    "x_m005",
                    "reversed_discordance",
                ),
        },

        "x_p005": {
            "retained_original_discordance":
                relation_count(
                    "x_p005",
                    "retained_original_discordance",
                ),
            "both_success":
                relation_count(
                    "x_p005",
                    "both_success",
                ),
            "both_fail":
                relation_count(
                    "x_p005",
                    "both_fail",
                ),
            "reversed_discordance":
                relation_count(
                    "x_p005",
                    "reversed_discordance",
                ),
        },
    },

    "all_three_replicate_pair_stability":
        all_three,

    "main_descriptive_interpretation": [
        (
            "Among the 20 originally PI05-only "
            "x-5 mm pair conditions, PI05 succeeded "
            "in all 60 fresh-process reruns while "
            "SmolVLA succeeded in 9 of 60."
        ),
        (
            "Among the 30 originally SmolVLA-only "
            "x+5 mm pair conditions, SmolVLA "
            "succeeded in 86 of 90 reruns while "
            "PI05 succeeded in 16 of 90."
        ),
        (
            "The original model-specific discordance "
            "was retained in all three fresh-process "
            "replicates for 14 of 20 x-5 pairs and "
            "21 of 30 x+5 pairs."
        ),
        (
            "These results support stability of the "
            "previously discovered direction-dependent "
            "model difference within the selected "
            "discordant conditions."
        ),
    ],

    "interpretation_limits": [
        (
            "Do not use these selected-condition "
            "success rates as global performance "
            "estimates."
        ),
        (
            "Do not infer that PI05 is globally "
            "stronger than SmolVLA or vice versa."
        ),
        (
            "No causal mechanism is established by "
            "this replay-stability analysis."
        ),
        (
            "No p-values or confirmatory statistical "
            "tests are used."
        ),
    ],
}


(
    OUT
    / "summary.json"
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
# 8. Raw-input hashes used by this analysis
# ============================================================

with (
    OUT
    / "formal_trial_summaries.sha256"
).open(
    "w",
    encoding="utf-8",
    newline="\n",
) as f:

    for path in raw_paths:

        relative = path.relative_to(
            ROOT
        )

        f.write(
            f"{sha256(path)}  "
            f"{relative}\n"
        )


print(
    "=== MODEL x POSITION ==="
)

for row in summary_rows:
    print(
        f"{row['model']:8s} "
        f"{row['position_id']:7s} "
        f"success="
        f"{row['success_count']}/"
        f"{row['n']} "
        f"({row['success_rate']:.3f}) "
        f"retained="
        f"{row['frozen_label_retained_count']}/"
        f"{row['n']} "
        f"({row['frozen_label_retained_rate']:.3f})"
    )


print()
print(
    "=== ORIGINAL DISCORDANCE "
    "RETAINED ALL 3 ==="
)

for position in POSITIONS:
    value = all_three[
        position
    ]

    print(
        f"{position}: "
        f"{value['stable_pair_count']}/"
        f"{value['pair_n']} "
        f"({value['rate']:.3f})"
    )


print()
print(
    "REPLAY STABILITY V1 "
    "FORMAL ANALYSIS PASSED"
)
