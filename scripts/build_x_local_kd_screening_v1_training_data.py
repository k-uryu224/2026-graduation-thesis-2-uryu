#!/usr/bin/env python3

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "x_local_kd_screening_v1_protocol.json"
)

DATASET_ROOT = (
    ROOT
    / "results/lerobot_datasets/"
    "so101_pick_object_train_dense_x_100eps"
)

MANIFEST_PATH = (
    DATASET_ROOT
    / "experiment_manifest.csv"
)

PARQUET_PATH = (
    DATASET_ROOT
    / "data/chunk-000/file-000.parquet"
)

OUTPUT_DIR = (
    ROOT
    / "results/x_local_kd_screening_v1/"
    "training_data"
)

DATASET_REPO_ID = (
    "local/so101_pick_object_train_dense_x_100eps"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()

    with path.open("rb") as f:
        while True:
            block = f.read(
                1024 * 1024
            )

            if not block:
                break

            h.update(block)

    return h.hexdigest()


def image_to_uint8_hwc(
    image: torch.Tensor,
) -> np.ndarray:
    image = (
        image
        .detach()
        .cpu()
    )

    if image.ndim != 3:
        raise RuntimeError(
            f"Unexpected image ndim: "
            f"{image.shape}"
        )

    if image.shape[0] != 3:
        raise RuntimeError(
            f"Expected CHW RGB image, "
            f"got {image.shape}"
        )

    image = (
        image
        .permute(1, 2, 0)
        .contiguous()
    )

    if torch.is_floating_point(
        image
    ):
        image = (
            image
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
        )
    else:
        image = image.to(
            torch.uint8
        )

    return (
        image
        .numpy()
        .copy()
    )


def load_protocol():
    with PROTOCOL_PATH.open(
        encoding="utf-8"
    ) as f:
        return json.load(f)


def load_manifest():
    with MANIFEST_PATH.open(
        newline="",
        encoding="utf-8",
    ) as f:
        return list(
            csv.DictReader(f)
        )


def select_source_episodes(
    protocol,
    manifest_rows,
):
    config = protocol[
        "auxiliary_training_data"
    ]

    positions = [
        float(x)
        for x in config[
            "positions_m"
        ]
    ]

    variation_ids = list(
        config[
            "variation_ids"
        ]
    )

    expected_count = int(
        config[
            "sample_count"
        ]
    )

    lookup = {}

    for row in manifest_rows:
        key = (
            round(
                float(
                    row["object_x_m"]
                ),
                6,
            ),
            row["variation_id"],
        )

        if key in lookup:
            raise RuntimeError(
                f"Duplicate manifest key: "
                f"{key}"
            )

        lookup[key] = row

    selected = []

    for object_x in positions:
        for variation_id in (
            variation_ids
        ):
            key = (
                round(
                    object_x,
                    6,
                ),
                variation_id,
            )

            if key not in lookup:
                raise RuntimeError(
                    f"Missing source episode: "
                    f"{key}"
                )

            selected.append(
                lookup[key]
            )

    if len(selected) != (
        expected_count
    ):
        raise RuntimeError(
            f"Expected "
            f"{expected_count} "
            f"samples, got "
            f"{len(selected)}"
        )

    forbidden = {
        round(float(x), 6)
        for x in config[
            "forbidden_positions_m"
        ]
    }

    for row in selected:
        x = round(
            float(
                row["object_x_m"]
            ),
            6,
        )

        if x in forbidden:
            raise RuntimeError(
                f"Forbidden x leaked "
                f"into training data: "
                f"{x}"
            )

    return selected


def load_parquet_arrays():
    table = pq.read_table(
        PARQUET_PATH,
        columns=[
            "observation.state",
            "action",
            "frame_index",
            "episode_index",
            "index",
        ],
    )

    states = np.asarray(
        table[
            "observation.state"
        ].to_pylist(),
        dtype=np.float32,
    )

    actions = np.asarray(
        table[
            "action"
        ].to_pylist(),
        dtype=np.float32,
    )

    frame_indices = np.asarray(
        table[
            "frame_index"
        ].to_numpy(),
        dtype=np.int64,
    )

    episode_indices = np.asarray(
        table[
            "episode_index"
        ].to_numpy(),
        dtype=np.int64,
    )

    global_indices = np.asarray(
        table[
            "index"
        ].to_numpy(),
        dtype=np.int64,
    )

    if states.shape[1:] != (6,):
        raise RuntimeError(
            f"Unexpected state "
            f"shape: {states.shape}"
        )

    if actions.shape[1:] != (6,):
        raise RuntimeError(
            f"Unexpected action "
            f"shape: {actions.shape}"
        )

    return {
        "states": states,
        "actions": actions,
        "frame_indices":
            frame_indices,
        "episode_indices":
            episode_indices,
        "global_indices":
            global_indices,
    }


def frame0_global_index(
    parquet,
    episode_index: int,
) -> int:
    mask = (
        (
            parquet[
                "episode_indices"
            ]
            == episode_index
        )
        & (
            parquet[
                "frame_indices"
            ]
            == 0
        )
    )

    found = np.flatnonzero(
        mask
    )

    if found.size != 1:
        raise RuntimeError(
            f"Expected exactly one "
            f"frame 0 for episode "
            f"{episode_index}, got "
            f"{found.size}"
        )

    row_index = int(
        found[0]
    )

    global_index = int(
        parquet[
            "global_indices"
        ][row_index]
    )

    if global_index != row_index:
        raise RuntimeError(
            "Dataset global index and "
            "parquet row index differ: "
            f"{global_index} vs "
            f"{row_index}"
        )

    return global_index


def action_chunk(
    parquet,
    episode_index: int,
) -> np.ndarray:
    mask = (
        parquet[
            "episode_indices"
        ]
        == episode_index
    )

    rows = np.flatnonzero(
        mask
    )

    frames = (
        parquet[
            "frame_indices"
        ][rows]
    )

    order = np.argsort(
        frames
    )

    rows = rows[order]
    frames = frames[order]

    wanted = np.arange(
        50,
        dtype=np.int64,
    )

    first_50_mask = (
        frames < 50
    )

    rows = rows[
        first_50_mask
    ]

    frames = frames[
        first_50_mask
    ]

    if not np.array_equal(
        frames,
        wanted,
    ):
        raise RuntimeError(
            f"Episode "
            f"{episode_index}: "
            f"expected frames 0..49, "
            f"got {frames.tolist()}"
        )

    chunk = (
        parquet[
            "actions"
        ][rows]
        .copy()
        .astype(np.float32)
    )

    if chunk.shape != (
        50,
        6,
    ):
        raise RuntimeError(
            f"Episode "
            f"{episode_index}: "
            f"bad chunk shape "
            f"{chunk.shape}"
        )

    return chunk


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: "
            f"{OUTPUT_DIR}"
        )

    protocol = (
        load_protocol()
    )

    manifest_rows = (
        load_manifest()
    )

    selected = (
        select_source_episodes(
            protocol,
            manifest_rows,
        )
    )

    parquet = (
        load_parquet_arrays()
    )

    dataset = LeRobotDataset(
        repo_id=DATASET_REPO_ID,
        root=DATASET_ROOT,
        video_backend="pyav",
        return_uint8=False,
    )

    expected_task = (
        protocol[
            "auxiliary_training_data"
        ][
            "instruction"
        ]
    )

    states = []
    top_images = []
    wrist_images = []
    targets = []

    object_xs = []
    variation_ids = []
    episode_indices = []
    source_global_indices = []

    output_manifest = []

    for sample_index, row in (
        enumerate(selected)
    ):
        episode_index = int(
            row["episode_index"]
        )

        object_x = float(
            row["object_x_m"]
        )

        variation_id = (
            row["variation_id"]
        )

        global_index = (
            frame0_global_index(
                parquet,
                episode_index,
            )
        )

        sample = dataset[
            global_index
        ]

        ds_episode = int(
            sample[
                "episode_index"
            ]
        )

        ds_frame = int(
            sample[
                "frame_index"
            ]
        )

        if ds_episode != (
            episode_index
        ):
            raise RuntimeError(
                f"Episode mismatch: "
                f"{ds_episode} vs "
                f"{episode_index}"
            )

        if ds_frame != 0:
            raise RuntimeError(
                f"Expected frame 0, "
                f"got {ds_frame}"
            )

        if sample[
            "task"
        ] != expected_task:
            raise RuntimeError(
                f"Task mismatch: "
                f"{sample['task']!r}"
            )

        state = (
            sample[
                "observation.state"
            ]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        parquet_state = (
            parquet[
                "states"
            ][global_index]
        )

        if not np.array_equal(
            state,
            parquet_state,
        ):
            max_diff = float(
                np.max(
                    np.abs(
                        state
                        - parquet_state
                    )
                )
            )

            raise RuntimeError(
                f"State mismatch for "
                f"episode "
                f"{episode_index}: "
                f"{max_diff}"
            )

        top = (
            image_to_uint8_hwc(
                sample[
                    "observation.images.top"
                ]
            )
        )

        wrist = (
            image_to_uint8_hwc(
                sample[
                    "observation.images.wrist"
                ]
            )
        )

        target = action_chunk(
            parquet,
            episode_index,
        )

        states.append(
            state
        )

        top_images.append(
            top
        )

        wrist_images.append(
            wrist
        )

        targets.append(
            target
        )

        object_xs.append(
            object_x
        )

        variation_ids.append(
            variation_id
        )

        episode_indices.append(
            episode_index
        )

        source_global_indices.append(
            global_index
        )

        output_manifest.append(
            {
                "sample_index":
                    sample_index,
                "source_episode_index":
                    episode_index,
                "source_global_index":
                    global_index,
                "object_x_m":
                    f"{object_x:.3f}",
                "variation_id":
                    variation_id,
                "observation_frame":
                    0,
                "target_start_frame":
                    0,
                "target_end_frame":
                    49,
            }
        )

        print(
            f"[{sample_index:02d}] "
            f"episode="
            f"{episode_index:03d} "
            f"x={object_x:.3f} "
            f"{variation_id}"
        )

    arrays = {
        "object_x_m":
            np.asarray(
                object_xs,
                dtype=np.float32,
            ),
        "variation_ids":
            np.asarray(
                variation_ids,
            ),
        "source_episode_indices":
            np.asarray(
                episode_indices,
                dtype=np.int64,
            ),
        "source_global_indices":
            np.asarray(
                source_global_indices,
                dtype=np.int64,
            ),
        "observation_state":
            np.stack(
                states
            ).astype(np.float32),
        "observation_images_top":
            np.stack(
                top_images
            ).astype(np.uint8),
        "observation_images_wrist":
            np.stack(
                wrist_images
            ).astype(np.uint8),
        "target_matched_control":
            np.stack(
                targets
            ).astype(np.float32),
    }

    expected_count = int(
        protocol[
            "auxiliary_training_data"
        ][
            "sample_count"
        ]
    )

    expected_shapes = {
        "object_x_m":
            (expected_count,),
        "variation_ids":
            (expected_count,),
        "source_episode_indices":
            (expected_count,),
        "source_global_indices":
            (expected_count,),
        "observation_state":
            (expected_count, 6),
        "observation_images_top":
            (
                expected_count,
                480,
                640,
                3,
            ),
        "observation_images_wrist":
            (
                expected_count,
                480,
                640,
                3,
            ),
        "target_matched_control":
            (
                expected_count,
                50,
                6,
            ),
    }

    for key, shape in (
        expected_shapes.items()
    ):
        if arrays[
            key
        ].shape != shape:
            raise RuntimeError(
                f"{key}: "
                f"expected {shape}, "
                f"got "
                f"{arrays[key].shape}"
            )

    expected_positions = {
        round(float(x), 3)
        for x in protocol[
            "auxiliary_training_data"
        ][
            "positions_m"
        ]
    }

    observed_positions = {
        round(float(x), 3)
        for x in arrays[
            "object_x_m"
        ]
    }

    if observed_positions != (
        expected_positions
    ):
        raise RuntimeError(
            "Position set mismatch."
        )

    for x in (
        expected_positions
    ):
        count = int(
            np.sum(
                np.isclose(
                    arrays[
                        "object_x_m"
                    ],
                    x,
                    atol=1e-7,
                )
            )
        )

        if count != 5:
            raise RuntimeError(
                f"x={x:.3f}: "
                f"expected 5, "
                f"got {count}"
            )

    expected_variations = set(
        protocol[
            "auxiliary_training_data"
        ][
            "variation_ids"
        ]
    )

    observed_variations = set(
        arrays[
            "variation_ids"
        ].tolist()
    )

    if observed_variations != (
        expected_variations
    ):
        raise RuntimeError(
            "Variation set mismatch."
        )

    for variation_id in (
        expected_variations
    ):
        count = int(
            np.sum(
                arrays[
                    "variation_ids"
                ]
                == variation_id
            )
        )

        if count != 5:
            raise RuntimeError(
                f"{variation_id}: "
                f"expected 5, "
                f"got {count}"
            )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    npz_path = (
        OUTPUT_DIR
        / "training_samples.npz"
    )

    np.savez_compressed(
        npz_path,
        **arrays,
    )

    manifest_path = (
        OUTPUT_DIR
        / "sample_manifest.csv"
    )

    with manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(
                output_manifest[
                    0
                ].keys()
            ),
            lineterminator="\n",
        )

        writer.writeheader()
        writer.writerows(
            output_manifest
        )

    source_lock = (
        OUTPUT_DIR
        / "source_inputs.sha256"
    )

    source_paths = [
        PROTOCOL_PATH,
        MANIFEST_PATH,
        PARQUET_PATH,
    ]

    with source_lock.open(
        "w",
        encoding="utf-8",
    ) as f:
        for path in source_paths:
            relative = (
                path
                .relative_to(ROOT)
            )

            f.write(
                f"{sha256_file(path)}  "
                f"{relative}\n"
            )

    metadata = {
        "experiment_id":
            "x_local_kd_screening_v1",
        "artifact":
            "matched_control_training_data",
        "sample_count":
            expected_count,
        "positions_m":
            sorted(
                expected_positions
            ),
        "variation_ids":
            sorted(
                expected_variations
            ),
        "observation_frame":
            0,
        "target_frames":
            [0, 49],
        "image_storage":
            "uint8 HWC RGB",
        "state_dtype":
            "float32",
        "target_dtype":
            "float32",
        "target_key":
            "target_matched_control",
        "teacher_used":
            False,
        "training_samples_sha256":
            sha256_file(
                npz_path
            ),
        "sample_manifest_sha256":
            sha256_file(
                manifest_path
            ),
        "source_inputs_sha256":
            sha256_file(
                source_lock
            ),
    }

    metadata_path = (
        OUTPUT_DIR
        / "metadata.json"
    )

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
            sort_keys=True,
        )

        f.write("\n")

    print()
    print(
        "training data:",
        npz_path,
    )

    print(
        "samples:",
        expected_count,
    )

    print(
        "state:",
        arrays[
            "observation_state"
        ].shape,
    )

    print(
        "top:",
        arrays[
            "observation_images_top"
        ].shape,
        arrays[
            "observation_images_top"
        ].dtype,
    )

    print(
        "wrist:",
        arrays[
            "observation_images_wrist"
        ].shape,
        arrays[
            "observation_images_wrist"
        ].dtype,
    )

    print(
        "target:",
        arrays[
            "target_matched_control"
        ].shape,
    )

    print("PASS")


if __name__ == "__main__":
    main()
