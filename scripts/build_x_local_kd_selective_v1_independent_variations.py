#!/usr/bin/env python3

import copy
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

SOURCE = (
    ROOT
    / "configs/trajectory/"
    "grasp_variations_v1.json"
)

OUTPUT = (
    ROOT
    / "configs/trajectory/"
    "grasp_variations_x_local_kd_"
    "selective_v1_independent_eval.json"
)

SEED = 20270201
COUNT = 10

IDS = [
    f"sel{i:02d}"
    for i in range(COUNT)
]

HOME_MIN = -2.0
HOME_MAX = 2.0

PRE_MIN = -0.005
PRE_MAX = 0.005


def get_variations(payload):
    if isinstance(
        payload,
        list,
    ):
        return payload

    if (
        isinstance(
            payload,
            dict,
        )
        and isinstance(
            payload.get("variations"),
            list,
        )
    ):
        return payload[
            "variations"
        ]

    raise RuntimeError(
        "Unsupported variation fixture root schema."
    )


def get_pre_key(item):
    candidates = [
        "pre_grasp_z_offset_m",
        "pregrasp_z_offset_m",
    ]

    found = [
        key
        for key in candidates
        if (
            key in item
            and isinstance(
                item[key],
                (int, float),
            )
        )
    ]

    if len(found) != 1:
        raise RuntimeError(
            "Could not uniquely identify "
            "pre-grasp z offset key. "
            f"Found: {found}"
        )

    return found[0]


def extract_home(item):
    for key in [
        "home_joint_offsets_deg",
        "home_joint_offset_deg",
    ]:
        if key not in item:
            continue

        value = item[key]

        if (
            isinstance(value, list)
            and len(value) == 5
            and all(
                isinstance(
                    x,
                    (int, float),
                )
                for x in value
            )
        ):
            return (
                "list",
                key,
                None,
                [
                    float(x)
                    for x in value
                ],
            )

        if (
            isinstance(value, dict)
            and len(value) == 5
            and all(
                isinstance(
                    x,
                    (int, float),
                )
                for x in value.values()
            )
        ):
            names = list(
                value.keys()
            )

            return (
                "dict",
                key,
                names,
                [
                    float(
                        value[name]
                    )
                    for name in names
                ],
            )

    flat_names = [
        "home_shoulder_pan_deg",
        "home_shoulder_lift_deg",
        "home_elbow_flex_deg",
        "home_wrist_flex_deg",
        "home_wrist_roll_deg",
    ]

    if all(
        (
            name in item
            and isinstance(
                item[name],
                (int, float),
            )
        )
        for name in flat_names
    ):
        return (
            "flat",
            None,
            flat_names,
            [
                float(
                    item[name]
                )
                for name in flat_names
            ],
        )

    raise RuntimeError(
        "Could not identify five home-joint "
        "offsets in fixture item. "
        f"Keys: {sorted(item.keys())}"
    )


def set_home(
    item,
    schema,
    key,
    names,
    values,
):
    values = [
        float(x)
        for x in values
    ]

    if schema == "list":
        item[key] = values
        return

    if schema == "dict":
        item[key] = {
            name:
                value
            for name, value
            in zip(
                names,
                values,
            )
        }
        return

    if schema == "flat":
        for name, value in zip(
            names,
            values,
        ):
            item[name] = value
        return

    raise RuntimeError(
        f"Unknown home schema: {schema}"
    )


def fingerprint(item):
    pre_key = get_pre_key(
        item
    )

    (
        schema,
        home_key,
        names,
        home,
    ) = extract_home(
        item
    )

    return (
        round(
            float(
                item[pre_key]
            ),
            12,
        ),
        *[
            round(
                float(x),
                12,
            )
            for x in home
        ],
    )


def main():
    if OUTPUT.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT}"
        )

    source_payload = json.loads(
        SOURCE.read_text(
            encoding="utf-8"
        )
    )

    old_variations = (
        get_variations(
            source_payload
        )
    )

    if len(
        old_variations
    ) != 20:
        raise RuntimeError(
            "Expected exactly 20 source variations, "
            f"got {len(old_variations)}"
        )

    old_ids = [
        item.get("id")
        for item in old_variations
    ]

    if len(
        set(old_ids)
    ) != 20:
        raise RuntimeError(
            "Source variation IDs are not unique."
        )

    for confirmation_id in IDS:
        if confirmation_id in old_ids:
            raise RuntimeError(
                "Independent ID already exists: "
                f"{confirmation_id}"
            )

    rng = np.random.default_rng(
        SEED
    )

    new_variations = []

    for i in range(
        COUNT
    ):
        #
        # Clone schema only. Values are newly sampled.
        #
        item = copy.deepcopy(
            old_variations[
                i
                % len(
                    old_variations
                )
            ]
        )

        if "id" not in item:
            raise RuntimeError(
                "Variation item has no 'id' field."
            )

        item["id"] = IDS[i]

        pre_key = get_pre_key(
            item
        )

        (
            home_schema,
            home_key,
            home_names,
            _,
        ) = extract_home(
            item
        )

        #
        # The generation order itself is frozen:
        # 1 pre-grasp z draw, then 5 home-joint draws.
        #
        pre_value = float(
            rng.uniform(
                PRE_MIN,
                PRE_MAX,
            )
        )

        home_values = (
            rng.uniform(
                HOME_MIN,
                HOME_MAX,
                size=5,
            )
            .astype(
                np.float64
            )
            .tolist()
        )

        item[
            pre_key
        ] = pre_value

        set_home(
            item,
            home_schema,
            home_key,
            home_names,
            home_values,
        )

        new_variations.append(
            item
        )

    old_fingerprints = {
        fingerprint(item)
        for item
        in old_variations
    }

    new_fingerprints = [
        fingerprint(item)
        for item
        in new_variations
    ]

    if len(
        set(
            new_fingerprints
        )
    ) != COUNT:
        raise RuntimeError(
            "Duplicate generated variations."
        )

    overlap = (
        old_fingerprints
        & set(
            new_fingerprints
        )
    )

    if overlap:
        raise RuntimeError(
            "Generated variation exactly duplicates "
            "an old variation."
        )

    for item in new_variations:
        fp = fingerprint(
            item
        )

        pre = fp[0]
        home = fp[1:]

        if not (
            PRE_MIN
            <= pre
            <= PRE_MAX
        ):
            raise RuntimeError(
                "Generated pre-grasp offset "
                "outside frozen bounds."
            )

        if not all(
            HOME_MIN
            <= value
            <= HOME_MAX
            for value
            in home
        ):
            raise RuntimeError(
                "Generated home offset "
                "outside frozen bounds."
            )

    output_payload = copy.deepcopy(
        source_payload
    )

    if isinstance(
        output_payload,
        list,
    ):
        output_payload = (
            new_variations
        )
    else:
        output_payload[
            "variations"
        ] = new_variations

        if (
            "count"
            in output_payload
            and isinstance(
                output_payload[
                    "count"
                ],
                int,
            )
        ):
            output_payload[
                "count"
            ] = COUNT

        if (
            "variation_count"
            in output_payload
            and isinstance(
                output_payload[
                    "variation_count"
                ],
                int,
            )
        ):
            output_payload[
                "variation_count"
            ] = COUNT

    OUTPUT.write_text(
        json.dumps(
            output_payload,
            indent=2,
            sort_keys=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "source variations:",
        len(
            old_variations
        ),
    )

    print(
        "generated variations:",
        COUNT,
    )

    print(
        "generation seed:",
        SEED,
    )

    print()

    for item in new_variations:
        fp = fingerprint(
            item
        )

        print(
            item["id"],
            "pre_z=",
            f"{fp[0]:+.9f}",
            "home_deg=",
            [
                round(
                    value,
                    6,
                )
                for value
                in fp[1:]
            ],
        )

    print()
    print(
        "old/new exact fingerprint overlap: 0"
    )

    print(
        "CAPABILITY MAP VARIATION FIXTURE GENERATED"
    )


if __name__ == "__main__":
    main()
