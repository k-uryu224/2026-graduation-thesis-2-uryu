#!/usr/bin/env python3

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "precision_place_kd_v1_protocol.json"
)

SOURCE_PATH = (
    ROOT
    / "results/precision_place_kd_v1/"
    "pointwise_kd_targets/"
    "training_samples_with_pointwise_kd.npz"
)

OUTPUT_DIR = (
    ROOT
    / "results/precision_place_kd_v1/"
    "selective_kd_targets"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: {OUTPUT_DIR}"
        )

    protocol = json.loads(
        PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    gate = protocol[
        "selective_gate"
    ]

    teacher_positions = {
        round(float(x), 3)
        for x in gate[
            "teacher_target_positions_m"
        ]
    }

    matched_positions = {
        round(float(x), 3)
        for x in gate[
            "matched_target_positions_m"
        ]
    }

    if teacher_positions != {0.260}:
        raise RuntimeError(
            f"Unexpected teacher positions: "
            f"{teacher_positions}"
        )

    if matched_positions != {
        0.220,
        0.240,
    }:
        raise RuntimeError(
            f"Unexpected matched positions: "
            f"{matched_positions}"
        )

    with np.load(
        SOURCE_PATH,
        allow_pickle=False,
    ) as data:
        arrays = {
            key: data[key].copy()
            for key in data.files
        }

    required = [
        "object_x_m",
        "variation_ids",
        "target_matched_control",
        "target_naive_pointwise_kd",
    ]

    for key in required:
        if key not in arrays:
            raise RuntimeError(
                f"Missing key: {key}"
            )

    xs = np.round(
        arrays[
            "object_x_m"
        ].astype(np.float64),
        3,
    )

    if xs.shape != (60,):
        raise RuntimeError(
            f"Unexpected x shape: {xs.shape}"
        )

    matched = arrays[
        "target_matched_control"
    ]

    teacher = arrays[
        "target_naive_pointwise_kd"
    ]

    if matched.shape != (60, 50, 6):
        raise RuntimeError(
            f"Bad matched shape: {matched.shape}"
        )

    if teacher.shape != (60, 50, 6):
        raise RuntimeError(
            f"Bad teacher shape: {teacher.shape}"
        )

    selective = matched.copy()

    teacher_mask = np.isclose(
        xs,
        0.260,
        atol=1e-8,
    )

    matched_mask = (
        np.isclose(
            xs,
            0.220,
            atol=1e-8,
        )
        |
        np.isclose(
            xs,
            0.240,
            atol=1e-8,
        )
    )

    if int(
        teacher_mask.sum()
    ) != 20:
        raise RuntimeError(
            "Expected 20 teacher-target samples."
        )

    if int(
        matched_mask.sum()
    ) != 40:
        raise RuntimeError(
            "Expected 40 matched-target samples."
        )

    if np.any(
        teacher_mask
        & matched_mask
    ):
        raise RuntimeError(
            "Gate masks overlap."
        )

    if not np.all(
        teacher_mask
        | matched_mask
    ):
        raise RuntimeError(
            "Unexpected training position."
        )

    selective[
        teacher_mask
    ] = teacher[
        teacher_mask
    ]

    if not np.array_equal(
        selective[
            matched_mask
        ],
        matched[
            matched_mask
        ],
    ):
        raise RuntimeError(
            "Matched portion changed."
        )

    if not np.array_equal(
        selective[
            teacher_mask
        ],
        teacher[
            teacher_mask
        ],
    ):
        raise RuntimeError(
            "Teacher portion mismatch."
        )

    arrays[
        "target_selective_pointwise_kd"
    ] = selective.astype(
        np.float32,
        copy=False,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    output_path = (
        OUTPUT_DIR
        / "training_samples_with_selective_kd.npz"
    )

    np.savez_compressed(
        output_path,
        **arrays,
    )

    assignment_path = (
        OUTPUT_DIR
        / "target_assignment.csv"
    )

    with assignment_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.writer(f)

        writer.writerow([
            "sample_index",
            "object_x_m",
            "variation_id",
            "target_source",
        ])

        for i in range(60):
            source = (
                "pi05"
                if teacher_mask[i]
                else "matched_demo"
            )

            writer.writerow([
                i,
                f"{xs[i]:.3f}",
                arrays[
                    "variation_ids"
                ][i],
                source,
            ])

    metadata = {
        "artifact":
            "precision_place_kd_v1_selective_targets",
        "sample_count":
            60,
        "teacher_target_sample_count":
            20,
        "matched_target_sample_count":
            40,
        "teacher_target_positions_m":
            [0.260],
        "matched_target_positions_m":
            [0.220, 0.240],
        "forbidden_positions_used": {
            "0.230": False,
            "0.250": False,
        },
        "source_training_data":
            str(
                SOURCE_PATH.relative_to(
                    ROOT
                )
            ),
        "source_training_data_sha256":
            sha256_file(
                SOURCE_PATH
            ),
        "protocol_sha256":
            sha256_file(
                PROTOCOL_PATH
            ),
        "target_assignment_sha256":
            sha256_file(
                assignment_path
            ),
        "output_sha256":
            sha256_file(
                output_path
            ),
    }

    (
        OUTPUT_DIR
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

    print(
        "output:",
        output_path,
    )
    print(
        "teacher samples:",
        int(
            teacher_mask.sum()
        ),
    )
    print(
        "matched samples:",
        int(
            matched_mask.sum()
        ),
    )
    print(
        "SELECTIVE TARGETS: PASS"
    )


if __name__ == "__main__":
    main()
