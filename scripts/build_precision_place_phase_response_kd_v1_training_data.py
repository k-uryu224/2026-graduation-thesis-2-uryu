#!/usr/bin/env python3

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

CONFIG = (
    ROOT
    / "configs/training/"
      "precision_place_phase_response_kd_v1_training_data.json"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            chunk = f.read(
                1024 * 1024
            )

            if not chunk:
                break

            h.update(chunk)

    return h.hexdigest()


def rms(x: np.ndarray) -> float:
    x = np.asarray(
        x,
        dtype=np.float64,
    )

    return float(
        np.sqrt(
            np.mean(
                np.square(x)
            )
        )
    )


def main():
    cfg = json.loads(
        CONFIG.read_text(
            encoding="utf-8"
        )
    )

    raw = (
        ROOT
        / cfg["raw_target_dir"]
    )

    out_dir = (
        ROOT
        / cfg["output_dir"]
    )

    out_npz = (
        out_dir
        / cfg["output_npz"]
    )

    sample_manifest = (
        out_dir
        / "sample_manifest.csv"
    )

    pair_manifest = (
        out_dir
        / "pair_manifest.csv"
    )

    metadata_path = (
        out_dir
        / "metadata.json"
    )

    for path in [
        out_npz,
        sample_manifest,
        pair_manifest,
        metadata_path,
    ]:
        if path.exists():
            raise RuntimeError(
                f"Output already exists: {path}"
            )

    snapshot_index = (
        raw
        / "inputs/snapshot_index.csv"
    )

    teacher_csv = (
        raw
        / "teacher_response_rows.csv"
    )

    if not snapshot_index.is_file():
        raise RuntimeError(
            f"Missing: {snapshot_index}"
        )

    if not teacher_csv.is_file():
        raise RuntimeError(
            f"Missing: {teacher_csv}"
        )

    variations = list(
        cfg["variation_ids"]
    )

    expected_variations = {
        f"p{i:02d}"
        for i in range(20)
    }

    if set(variations) != expected_variations:
        raise RuntimeError(
            "Unexpected variation IDs."
        )

    rollout_seed = int(
        cfg["source_rollout_seed"]
    )

    response_seeds = [
        int(x)
        for x in cfg[
            "teacher_response_seeds"
        ]
    ]

    if len(response_seeds) != 5:
        raise RuntimeError(
            "Expected exactly five teacher seeds."
        )

    phase = str(
        cfg["source_phase"]
    )

    if phase != "t3":
        raise RuntimeError(
            f"Expected frozen phase t3, got {phase}"
        )

    action_steps = int(
        cfg["action_steps"]
    )

    action_dim = int(
        cfg["action_dim"]
    )

    if (
        action_steps != 50
        or action_dim != 6
    ):
        raise RuntimeError(
            "Unexpected action shape."
        )

    joint_order = list(
        cfg["joint_order"]
    )

    if len(joint_order) != 6:
        raise RuntimeError(
            "Unexpected joint order."
        )

    # --------------------------------------------------
    # Snapshot index: exactly one t3 snapshot / variation.
    # --------------------------------------------------

    with snapshot_index.open(
        newline="",
        encoding="utf-8",
    ) as f:
        snapshot_rows = list(
            csv.DictReader(f)
        )

    t3_snapshot_rows = [
        row
        for row in snapshot_rows
        if (
            row["phase"] == phase
            and int(
                row["rollout_seed"]
            ) == rollout_seed
        )
    ]

    if len(t3_snapshot_rows) != 20:
        raise RuntimeError(
            "Expected 20 t3 snapshot rows, "
            f"got {len(t3_snapshot_rows)}"
        )

    snapshot_by_variation = {}

    for row in t3_snapshot_rows:
        variation = row[
            "variation_id"
        ]

        if variation in snapshot_by_variation:
            raise RuntimeError(
                f"Duplicate snapshot: {variation}"
            )

        snapshot_by_variation[
            variation
        ] = row

    if set(
        snapshot_by_variation
    ) != expected_variations:
        raise RuntimeError(
            "t3 snapshot variation mismatch."
        )

    # --------------------------------------------------
    # Teacher rows.
    # --------------------------------------------------

    values = {}

    total_t3_rows = 0

    with teacher_csv.open(
        newline="",
        encoding="utf-8",
    ) as f:
        reader = csv.DictReader(f)

        for row in reader:
            if row["phase"] != phase:
                continue

            if int(
                row["rollout_seed"]
            ) != rollout_seed:
                raise RuntimeError(
                    "Unexpected t3 rollout seed."
                )

            if row["model"] != "teacher":
                raise RuntimeError(
                    "Unexpected model."
                )

            variation = row[
                "variation_id"
            ]

            if variation not in expected_variations:
                raise RuntimeError(
                    f"Unexpected variation: {variation}"
                )

            seed = int(
                row["response_seed"]
            )

            if seed not in response_seeds:
                raise RuntimeError(
                    f"Unexpected response seed: {seed}"
                )

            step = int(
                row["action_step"]
            )

            joint_index = int(
                row["joint_index"]
            )

            if not (
                0 <= step < action_steps
            ):
                raise RuntimeError(
                    f"Bad action step: {step}"
                )

            if not (
                0 <= joint_index < action_dim
            ):
                raise RuntimeError(
                    f"Bad joint index: {joint_index}"
                )

            if (
                row["joint"]
                != joint_order[
                    joint_index
                ]
            ):
                raise RuntimeError(
                    "Joint name/order mismatch: "
                    f"{row['joint']} "
                    f"{joint_index}"
                )

            x240 = float(
                row["action_x240"]
            )

            x260 = float(
                row["action_x260"]
            )

            response = float(
                row["response"]
            )

            if not all(
                math.isfinite(x)
                for x in [
                    x240,
                    x260,
                    response,
                ]
            ):
                raise RuntimeError(
                    "Non-finite teacher action."
                )

            # CSV values originate from float32 action tensors.
            # Allow only float32-scale serialization/subtraction error.
            if not math.isclose(
                x260 - x240,
                response,
                rel_tol=0.0,
                abs_tol=2e-7,
            ):
                raise RuntimeError(
                    "Response column mismatch."
                )

            key = (
                variation,
                seed,
                step,
                joint_index,
            )

            if key in values:
                raise RuntimeError(
                    f"Duplicate teacher row: {key}"
                )

            values[key] = (
                x240,
                x260,
            )

            total_t3_rows += 1

    expected_t3_rows = (
        20
        * len(response_seeds)
        * action_steps
        * action_dim
    )

    if total_t3_rows != expected_t3_rows:
        raise RuntimeError(
            "Unexpected t3 row count: "
            f"{total_t3_rows} "
            f"!= {expected_t3_rows}"
        )

    # --------------------------------------------------
    # Build 40 observation samples.
    # --------------------------------------------------

    observation_state = []
    observation_top = []
    observation_wrist = []

    teacher_targets = []

    object_x = []
    variation_ids = []
    pair_index_values = []
    pair_side = []

    source_frame_index = []
    first_contact_frame = []

    teacher_response_mean = []

    sample_rows = []
    pair_rows = []

    for pair_index, variation in enumerate(
        variations
    ):
        row = snapshot_by_variation[
            variation
        ]

        snapshot_path = (
            raw
            / "inputs"
            / row["file"]
        )

        if not snapshot_path.is_file():
            raise RuntimeError(
                f"Missing snapshot: {snapshot_path}"
            )

        with np.load(
            snapshot_path,
            allow_pickle=False,
        ) as d:
            required = {
                "state_x0",
                "top_x0",
                "wrist_x0",
                "state_x1",
                "top_x1",
                "wrist_x1",
            }

            if set(d.files) != required:
                raise RuntimeError(
                    f"Unexpected NPZ keys: {d.files}"
                )

            state_x0 = (
                d["state_x0"]
                .copy()
                .astype(np.float32)
            )

            state_x1 = (
                d["state_x1"]
                .copy()
                .astype(np.float32)
            )

            top_x0 = d[
                "top_x0"
            ].copy()

            top_x1 = d[
                "top_x1"
            ].copy()

            wrist_x0 = d[
                "wrist_x0"
            ].copy()

            wrist_x1 = d[
                "wrist_x1"
            ].copy()

        if (
            state_x0.shape != (6,)
            or state_x1.shape != (6,)
        ):
            raise RuntimeError(
                "Unexpected state shape."
            )

        for image in [
            top_x0,
            top_x1,
            wrist_x0,
            wrist_x1,
        ]:
            if (
                image.shape
                != (480, 640, 3)
            ):
                raise RuntimeError(
                    "Unexpected image shape."
                )

            if image.dtype != np.uint8:
                raise RuntimeError(
                    "Expected uint8 image."
                )

        if not np.array_equal(
            state_x0,
            state_x1,
        ):
            raise RuntimeError(
                "State differs within x pair."
            )

        per_seed_x240 = []
        per_seed_x260 = []

        for seed in response_seeds:
            a240 = np.empty(
                (
                    action_steps,
                    action_dim,
                ),
                dtype=np.float64,
            )

            a260 = np.empty_like(
                a240
            )

            for step in range(
                action_steps
            ):
                for joint in range(
                    action_dim
                ):
                    key = (
                        variation,
                        seed,
                        step,
                        joint,
                    )

                    if key not in values:
                        raise RuntimeError(
                            f"Missing teacher row: {key}"
                        )

                    (
                        a240[
                            step,
                            joint,
                        ],
                        a260[
                            step,
                            joint,
                        ],
                    ) = values[key]

            per_seed_x240.append(
                a240
            )

            per_seed_x260.append(
                a260
            )

        mean_x240 = np.mean(
            np.stack(
                per_seed_x240,
                axis=0,
            ),
            axis=0,
        ).astype(
            np.float32
        )

        mean_x260 = np.mean(
            np.stack(
                per_seed_x260,
                axis=0,
            ),
            axis=0,
        ).astype(
            np.float32
        )

        mean_response = (
            mean_x260.astype(
                np.float64
            )
            - mean_x240.astype(
                np.float64
            )
        ).astype(
            np.float32
        )

        teacher_response_mean.append(
            mean_response
        )

        frame_index = int(
            row["frame_index"]
        )

        contact_frame = int(
            row[
                "first_contact_frame"
            ]
        )

        sides = [
            (
                0,
                0.240,
                state_x0,
                top_x0,
                wrist_x0,
                mean_x240,
            ),
            (
                1,
                0.260,
                state_x1,
                top_x1,
                wrist_x1,
                mean_x260,
            ),
        ]

        for (
            side,
            x,
            state,
            top,
            wrist,
            target,
        ) in sides:
            sample_index = len(
                observation_state
            )

            observation_state.append(
                state
            )

            observation_top.append(
                top
            )

            observation_wrist.append(
                wrist
            )

            teacher_targets.append(
                target
            )

            object_x.append(
                x
            )

            variation_ids.append(
                variation
            )

            pair_index_values.append(
                pair_index
            )

            pair_side.append(
                side
            )

            source_frame_index.append(
                frame_index
            )

            first_contact_frame.append(
                contact_frame
            )

            sample_rows.append({
                "sample_index":
                    sample_index,
                "pair_index":
                    pair_index,
                "variation_id":
                    variation,
                "pair_side":
                    side,
                "object_x_m":
                    x,
                "phase":
                    phase,
                "source_rollout_seed":
                    rollout_seed,
                "frame_index":
                    frame_index,
                "first_contact_frame":
                    contact_frame,
                "snapshot_file":
                    row["file"],
            })

        pair_rows.append({
            "pair_index":
                pair_index,
            "variation_id":
                variation,
            "phase":
                phase,
            "reference_x_m":
                0.240,
            "target_x_m":
                0.260,
            "teacher_seed_count":
                len(
                    response_seeds
                ),
            "teacher_response_rms_physical":
                rms(
                    mean_response
                ),
            "frame_index":
                frame_index,
            "first_contact_frame":
                contact_frame,
        })

    observation_state = np.stack(
        observation_state,
        axis=0,
    ).astype(np.float32)

    observation_top = np.stack(
        observation_top,
        axis=0,
    )

    observation_wrist = np.stack(
        observation_wrist,
        axis=0,
    )

    teacher_targets = np.stack(
        teacher_targets,
        axis=0,
    ).astype(np.float32)

    teacher_response_mean = np.stack(
        teacher_response_mean,
        axis=0,
    ).astype(np.float32)

    if observation_state.shape != (
        40,
        6,
    ):
        raise RuntimeError(
            f"Bad state shape: {observation_state.shape}"
        )

    if observation_top.shape != (
        40,
        480,
        640,
        3,
    ):
        raise RuntimeError(
            f"Bad top shape: {observation_top.shape}"
        )

    if observation_wrist.shape != (
        40,
        480,
        640,
        3,
    ):
        raise RuntimeError(
            f"Bad wrist shape: {observation_wrist.shape}"
        )

    if teacher_targets.shape != (
        40,
        50,
        6,
    ):
        raise RuntimeError(
            f"Bad target shape: {teacher_targets.shape}"
        )

    if teacher_response_mean.shape != (
        20,
        50,
        6,
    ):
        raise RuntimeError(
            "Bad response shape: "
            f"{teacher_response_mean.shape}"
        )

    if not np.isfinite(
        teacher_targets
    ).all():
        raise RuntimeError(
            "Non-finite target."
        )

    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.savez_compressed(
        out_npz,
        observation_state=
            observation_state,
        observation_images_top=
            observation_top,
        observation_images_wrist=
            observation_wrist,
        target_phase_teacher_mean_physical=
            teacher_targets,
        teacher_response_mean_physical=
            teacher_response_mean,
        object_x_m=np.asarray(
            object_x,
            dtype=np.float32,
        ),
        variation_ids=np.asarray(
            variation_ids,
            dtype="<U3",
        ),
        pair_index=np.asarray(
            pair_index_values,
            dtype=np.int64,
        ),
        pair_side=np.asarray(
            pair_side,
            dtype=np.int8,
        ),
        source_phase=np.asarray(
            [phase] * 40,
            dtype="<U2",
        ),
        source_rollout_seed=np.asarray(
            [rollout_seed] * 40,
            dtype=np.int64,
        ),
        source_frame_index=np.asarray(
            source_frame_index,
            dtype=np.int64,
        ),
        first_contact_frame=np.asarray(
            first_contact_frame,
            dtype=np.int64,
        ),
        teacher_response_seeds=np.asarray(
            response_seeds,
            dtype=np.int64,
        ),
        joint_names=np.asarray(
            joint_order,
            dtype="<U32",
        ),
    )

    with sample_manifest.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        fieldnames = list(
            sample_rows[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            sample_rows
        )

    with pair_manifest.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        fieldnames = list(
            pair_rows[0].keys()
        )

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(
            pair_rows
        )

    metadata = {
        "experiment_id":
            cfg["experiment_id"],
        "source_phase":
            phase,
        "source_rollout_seed":
            rollout_seed,
        "reference_x_m":
            0.240,
        "target_x_m":
            0.260,
        "variation_count":
            20,
        "observation_count":
            40,
        "pair_count":
            20,
        "teacher_response_seeds":
            response_seeds,
        "teacher_seed_reduction":
            cfg[
                "teacher_seed_reduction"
            ],
        "action_shape":
            [50, 6],
        "teacher_target_coordinate_system":
            "physical_postprocessed_action",
        "student_normalization":
            "deferred_to_frozen_SmolVLA_preprocessor_during_calibration_and_training",
        "raw_teacher_csv":
            str(
                teacher_csv.relative_to(
                    ROOT
                )
            ),
        "raw_teacher_csv_sha256":
            sha256_file(
                teacher_csv
            ),
        "snapshot_index":
            str(
                snapshot_index.relative_to(
                    ROOT
                )
            ),
        "snapshot_index_sha256":
            sha256_file(
                snapshot_index
            ),
        "config":
            str(
                CONFIG.relative_to(
                    ROOT
                )
            ),
        "config_sha256":
            sha256_file(
                CONFIG
            ),
        "output_npz":
            str(
                out_npz.relative_to(
                    ROOT
                )
            ),
        "output_npz_sha256":
            sha256_file(
                out_npz
            ),
    }

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "PHASE RESPONSE KD V1 TRAINING DATA: PASS"
    )

    print(
        "samples:",
        observation_state.shape[0],
    )

    print(
        "pairs:",
        teacher_response_mean.shape[0],
    )

    print(
        "target shape:",
        teacher_targets.shape,
    )

    print(
        "response shape:",
        teacher_response_mean.shape,
    )

    print(
        "output:",
        out_npz,
    )


if __name__ == "__main__":
    main()
