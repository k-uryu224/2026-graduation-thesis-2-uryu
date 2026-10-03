#!/usr/bin/env python3

import json
from pathlib import Path

import numpy as np


SOURCE = Path(
    "results/x_local_kd_screening_v2/"
    "pointwise_kd_targets/"
    "training_samples_with_pointwise_kd.npz"
)

OUT_DIR = Path(
    "results/x_local_kd_selective_v1/"
    "training_data"
)

OUT_DATA = (
    OUT_DIR
    / "training_samples_selective_kd.npz"
)

OUT_META = (
    OUT_DIR
    / "metadata.json"
)

TEACHER_ON = {
    0.230,
    0.240,
}

MATCHED_ON = {
    0.220,
    0.250,
    0.260,
}


def main():
    if OUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: {OUT_DIR}"
        )

    with np.load(
        SOURCE,
        allow_pickle=False,
    ) as src:
        arrays = {
            key: src[key].copy()
            for key in src.files
        }

    required = {
        "object_x_m",
        "target_matched_control",
        "target_naive_pointwise_kd",
    }

    missing = required - set(arrays)

    if missing:
        raise RuntimeError(
            f"Missing keys: {sorted(missing)}"
        )

    x = arrays[
        "object_x_m"
    ].astype(
        np.float64
    )

    matched = arrays[
        "target_matched_control"
    ]

    teacher = arrays[
        "target_naive_pointwise_kd"
    ]

    if matched.shape != teacher.shape:
        raise RuntimeError(
            "Matched/KD target shape mismatch"
        )

    teacher_mask = np.zeros(
        len(x),
        dtype=bool,
    )

    matched_mask = np.zeros(
        len(x),
        dtype=bool,
    )

    for i, value in enumerate(x):
        if any(
            np.isclose(
                value,
                allowed,
                atol=1e-7,
                rtol=0.0,
            )
            for allowed in TEACHER_ON
        ):
            teacher_mask[i] = True

        elif any(
            np.isclose(
                value,
                allowed,
                atol=1e-7,
                rtol=0.0,
            )
            for allowed in MATCHED_ON
        ):
            matched_mask[i] = True

        else:
            raise RuntimeError(
                f"Unexpected training x: {value}"
            )

    if np.any(
        teacher_mask
        & matched_mask
    ):
        raise RuntimeError(
            "Gate masks overlap"
        )

    if not np.all(
        teacher_mask
        | matched_mask
    ):
        raise RuntimeError(
            "Some samples are ungated"
        )

    if int(
        teacher_mask.sum()
    ) != 10:
        raise RuntimeError(
            "Expected 10 teacher samples"
        )

    if int(
        matched_mask.sum()
    ) != 15:
        raise RuntimeError(
            "Expected 15 matched samples"
        )

    selective = matched.copy()

    selective[
        teacher_mask
    ] = teacher[
        teacher_mask
    ]

    if not np.array_equal(
        selective[
            teacher_mask
        ],
        teacher[
            teacher_mask
        ],
    ):
        raise RuntimeError(
            "Teacher target copy mismatch"
        )

    if not np.array_equal(
        selective[
            matched_mask
        ],
        matched[
            matched_mask
        ],
    ):
        raise RuntimeError(
            "Matched target copy mismatch"
        )

    arrays[
        "target_selective_kd"
    ] = selective

    arrays[
        "selective_teacher_mask"
    ] = teacher_mask

    OUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    np.savez_compressed(
        OUT_DATA,
        **arrays,
    )

    counts = {}

    for value in sorted(
        set(
            round(
                float(v),
                3,
            )
            for v in x
        )
    ):
        mask = np.isclose(
            x,
            value,
            atol=1e-7,
            rtol=0.0,
        )

        counts[
            f"{value:.3f}"
        ] = {
            "sample_count":
                int(mask.sum()),

            "teacher_target_count":
                int(
                    (
                        mask
                        & teacher_mask
                    ).sum()
                ),

            "matched_target_count":
                int(
                    (
                        mask
                        & matched_mask
                    ).sum()
                ),
        }

    metadata = {
        "experiment_id":
            "x_local_kd_selective_v1",

        "source_data":
            str(SOURCE),

        "target_key":
            "target_selective_kd",

        "gate_rule":
            (
                "teacher target iff "
                "capability-map teacher advantage >= 3"
            ),

        "teacher_positions_m": [
            0.230,
            0.240,
        ],

        "matched_positions_m": [
            0.220,
            0.250,
            0.260,
        ],

        "teacher_target_sample_count":
            int(
                teacher_mask.sum()
            ),

        "matched_target_sample_count":
            int(
                matched_mask.sum()
            ),

        "per_position":
            counts,
    }

    OUT_META.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "teacher-target samples:",
        int(
            teacher_mask.sum()
        ),
    )

    print(
        "matched-target samples:",
        int(
            matched_mask.sum()
        ),
    )

    print()
    print(
        json.dumps(
            metadata,
            indent=2,
        )
    )

    print()
    print(
        "SELECTIVE KD TRAINING TARGET BUILT"
    )


if __name__ == "__main__":
    main()
