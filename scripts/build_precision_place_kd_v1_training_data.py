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
    "precision_place_kd_v1_protocol.json"
)

OUTPUT_DIR = (
    ROOT
    / "results/precision_place_kd_v1/"
    "training_data"
)

DATASET_REPO_ID = (
    "local/"
    "so101_precision_place_train_v2_no_msaa_60eps"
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
            f"Unexpected image ndim: {image.shape}"
        )

    if image.shape[0] != 3:
        raise RuntimeError(
            "Expected CHW RGB image, "
            f"got {image.shape}"
        )

    image = (
        image
        .permute(1, 2, 0)
        .contiguous()
    )

    if torch.is_floating_point(image):
        image = (
            image
            .clamp(0.0, 1.0)
            .mul(255.0)
            .round()
            .to(torch.uint8)
        )
    else:
        image = image.to(torch.uint8)

    return image.numpy().copy()


def load_protocol():
    with PROTOCOL_PATH.open(
        encoding="utf-8"
    ) as f:
        return json.load(f)


def resolve_source_paths(protocol):
    sources = protocol["sources"]

    dataset_root = (
        ROOT / sources["dataset_root"]
    )

    manifest_path = (
        ROOT / sources["dataset_manifest"]
    )

    parquet_path = (
        dataset_root
        / "data/chunk-000/file-000.parquet"
    )

    return (
        dataset_root,
        manifest_path,
        parquet_path,
    )


def load_manifest(path: Path):
    with path.open(
        encoding="utf-8"
    ) as f:
        return json.load(f)


def select_source_episodes(
    protocol,
    manifest,
):
    cfg = protocol["training_samples"]

    positions = [
        round(float(x), 6)
        for x in cfg["positions_m"]
    ]

    variations = list(
        cfg["variation_ids"]
    )

    expected_count = int(
        cfg["sample_count"]
    )

    forbidden = {
        round(float(x), 6)
        for x in cfg[
            "forbidden_positions_m"
        ]
    }

    if manifest["instruction"] != (
        cfg["instruction"]
    ):
        raise RuntimeError(
            "Instruction mismatch: "
            f"{manifest['instruction']!r}"
        )

    if int(
        manifest["render_offsamples"]
    ) != 0:
        raise RuntimeError(
            "Expected render_offsamples=0."
        )

    episodes = manifest["episodes"]

    lookup = {}

    for row in episodes:
        center = row["source_center_m"]

        if len(center) != 3:
            raise RuntimeError(
                f"Bad source center: {center}"
            )

        x = round(
            float(center[0]),
            6,
        )

        y = float(center[1])
        z = float(center[2])

        if not np.isclose(y, 0.0):
            raise RuntimeError(
                f"Unexpected y={y}"
            )

        if not np.isclose(z, 0.065):
            raise RuntimeError(
                f"Unexpected z={z}"
            )

        if not bool(row["success"]):
            raise RuntimeError(
                "Unsuccessful source episode: "
                f"{row['episode_index']}"
            )

        if int(row["frame_count"]) != 406:
            raise RuntimeError(
                "Unexpected frame count for "
                f"episode {row['episode_index']}: "
                f"{row['frame_count']}"
            )

        key = (
            x,
            row["variation_id"],
        )

        if key in lookup:
            raise RuntimeError(
                f"Duplicate manifest key: {key}"
            )

        lookup[key] = row

    selected = []

    for x in positions:
        if x in forbidden:
            raise RuntimeError(
                f"Forbidden training x: {x}"
            )

        for variation in variations:
            key = (
                x,
                variation,
            )

            if key not in lookup:
                raise RuntimeError(
                    "Missing source episode: "
                    f"{key}"
                )

            selected.append(
                lookup[key]
            )

    if len(selected) != expected_count:
        raise RuntimeError(
            f"Expected {expected_count} "
            f"samples, got {len(selected)}"
        )

    for row in selected:
        x = round(
            float(
                row[
                    "source_center_m"
                ][0]
            ),
            6,
        )

        if x in forbidden:
            raise RuntimeError(
                "Forbidden x leaked into "
                f"training data: {x}"
            )

    return selected


def load_parquet_arrays(path: Path):
    table = pq.read_table(
        path,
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
            "Unexpected state shape: "
            f"{states.shape}"
        )

    if actions.shape[1:] != (6,):
        raise RuntimeError(
            "Unexpected action shape: "
            f"{actions.shape}"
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

    found = np.flatnonzero(mask)

    if found.size != 1:
        raise RuntimeError(
            "Expected exactly one frame 0 "
            f"for episode {episode_index}, "
            f"got {found.size}"
        )

    row_index = int(found[0])

    global_index = int(
        parquet[
            "global_indices"
        ][row_index]
    )

    if global_index != row_index:
        raise RuntimeError(
            "Dataset global index and "
            "parquet row index differ: "
            f"{global_index} vs {row_index}"
        )

    return global_index


def action_chunk(
    parquet,
    episode_index: int,
    start_frame: int,
    end_frame: int,
) -> np.ndarray:
    mask = (
        parquet[
            "episode_indices"
        ]
        == episode_index
    )

    rows = np.flatnonzero(mask)

    frames = (
        parquet[
            "frame_indices"
        ][rows]
    )

    order = np.argsort(frames)
    rows = rows[order]
    frames = frames[order]

    wanted = np.arange(
        start_frame,
        end_frame + 1,
        dtype=np.int64,
    )

    select = (
        (frames >= start_frame)
        & (frames <= end_frame)
    )

    rows = rows[select]
    frames = frames[select]

    if not np.array_equal(
        frames,
        wanted,
    ):
        raise RuntimeError(
            f"Episode {episode_index}: "
            "unexpected action frames "
            f"{frames.tolist()}"
        )

    chunk = (
        parquet[
            "actions"
        ][rows]
        .copy()
        .astype(np.float32)
    )

    expected_shape = (
        len(wanted),
        6,
    )

    if chunk.shape != expected_shape:
        raise RuntimeError(
            f"Episode {episode_index}: "
            f"expected {expected_shape}, "
            f"got {chunk.shape}"
        )

    return chunk


def main():
    if OUTPUT_DIR.exists():
        raise RuntimeError(
            f"Output already exists: "
            f"{OUTPUT_DIR}"
        )

    protocol = load_protocol()

    (
        dataset_root,
        manifest_path,
        parquet_path,
    ) = resolve_source_paths(protocol)

    for path in (
        dataset_root,
        manifest_path,
        parquet_path,
    ):
        if not path.exists():
            raise RuntimeError(
                f"Missing source: {path}"
            )

    manifest = load_manifest(
        manifest_path
    )

    selected = select_source_episodes(
        protocol,
        manifest,
    )

    parquet = load_parquet_arrays(
        parquet_path
    )

    dataset = LeRobotDataset(
        repo_id=DATASET_REPO_ID,
        root=dataset_root,
        video_backend="pyav",
        return_uint8=False,
    )

    cfg = protocol[
        "training_samples"
    ]

    expected_task = cfg[
        "instruction"
    ]

    start_frame = int(
        cfg[
            "matched_target_start_frame"
        ]
    )

    end_frame = int(
        cfg[
            "matched_target_end_frame"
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

    manifest_rows = []

    print(
        "=== BUILD PRECISION PLACE "
        "KD V1 TRAINING DATA ==="
    )

    for sample_index, row in enumerate(
        selected
    ):
        episode_index = int(
            row["episode_index"]
        )

        object_x = float(
            row["source_center_m"][0]
        )

        variation_id = (
            row["variation_id"]
        )

        global_index = frame0_global_index(
            parquet,
            episode_index,
        )

        sample = dataset[
            global_index
        ]

        ds_episode = int(
            sample["episode_index"]
        )

        ds_frame = int(
            sample["frame_index"]
        )

        if ds_episode != episode_index:
            raise RuntimeError(
                "Episode mismatch: "
                f"{ds_episode} vs "
                f"{episode_index}"
            )

        if ds_frame != 0:
            raise RuntimeError(
                "Expected observation "
                f"frame 0, got {ds_frame}"
            )

        if sample["task"] != expected_task:
            raise RuntimeError(
                "Task mismatch: "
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
                "State mismatch for "
                f"episode {episode_index}: "
                f"{max_diff}"
            )

        top = image_to_uint8_hwc(
            sample[
                "observation.images.top"
            ]
        )

        wrist = image_to_uint8_hwc(
            sample[
                "observation.images.wrist"
            ]
        )

        target = action_chunk(
            parquet,
            episode_index,
            start_frame,
            end_frame,
        )

        states.append(state)
        top_images.append(top)
        wrist_images.append(wrist)
        targets.append(target)

        object_xs.append(object_x)
        variation_ids.append(
            variation_id
        )
        episode_indices.append(
            episode_index
        )
        source_global_indices.append(
            global_index
        )

        manifest_rows.append({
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
                start_frame,
            "target_end_frame":
                end_frame,
        })

        print(
            f"[{sample_index + 1:02d}/"
            f"{len(selected):02d}] "
            f"x={object_x:.3f} "
            f"variation={variation_id} "
            f"episode={episode_index} "
            f"global={global_index}"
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
                dtype="<U3",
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

    expected_n = int(
        cfg["sample_count"]
    )

    expected_shapes = {
        "object_x_m":
            (expected_n,),
        "variation_ids":
            (expected_n,),
        "source_episode_indices":
            (expected_n,),
        "source_global_indices":
            (expected_n,),
        "observation_state":
            (expected_n, 6),
        "observation_images_top":
            (
                expected_n,
                480,
                640,
                3,
            ),
        "observation_images_wrist":
            (
                expected_n,
                480,
                640,
                3,
            ),
        "target_matched_control":
            (
                expected_n,
                50,
                6,
            ),
    }

    for key, expected in (
        expected_shapes.items()
    ):
        actual = arrays[key].shape

        if actual != expected:
            raise RuntimeError(
                f"{key}: expected "
                f"{expected}, got {actual}"
            )

    if not np.isfinite(
        arrays[
            "observation_state"
        ]
    ).all():
        raise RuntimeError(
            "Non-finite state."
        )

    if not np.isfinite(
        arrays[
            "target_matched_control"
        ]
    ).all():
        raise RuntimeError(
            "Non-finite matched target."
        )

    xs = np.round(
        arrays["object_x_m"]
        .astype(np.float64),
        3,
    )

    unique_x, counts = np.unique(
        xs,
        return_counts=True,
    )

    expected_counts = {
        0.220: 20,
        0.240: 20,
        0.260: 20,
    }

    actual_counts = {
        round(float(x), 3):
            int(count)
        for x, count in zip(
            unique_x,
            counts,
        )
    }

    if actual_counts != expected_counts:
        raise RuntimeError(
            "Unexpected position counts: "
            f"{actual_counts}"
        )

    if np.any(
        np.isclose(xs, 0.230)
    ):
        raise RuntimeError(
            "Forbidden x=0.230 leaked."
        )

    if np.any(
        np.isclose(xs, 0.250)
    ):
        raise RuntimeError(
            "Forbidden x=0.250 leaked."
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

    sample_manifest_path = (
        OUTPUT_DIR
        / "sample_manifest.csv"
    )

    with sample_manifest_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_index",
                "source_episode_index",
                "source_global_index",
                "object_x_m",
                "variation_id",
                "observation_frame",
                "target_start_frame",
                "target_end_frame",
            ],
        )

        writer.writeheader()
        writer.writerows(
            manifest_rows
        )

    metadata = {
        "artifact":
            "precision_place_kd_v1_training_data",
        "protocol_id":
            protocol["id"],
        "sample_count":
            expected_n,
        "position_counts":
            {
                f"{key:.3f}": value
                for key, value
                in expected_counts.items()
            },
        "variation_count_per_position":
            20,
        "observation_frame":
            0,
        "matched_target_frames":
            [
                start_frame,
                end_frame,
            ],
        "matched_target_shape":
            [
                expected_n,
                50,
                6,
            ],
        "instruction":
            expected_task,
        "render_offsamples":
            int(
                manifest[
                    "render_offsamples"
                ]
            ),
        "forbidden_positions_used":
            {
                "0.230": False,
                "0.250": False,
            },
        "source_dataset_root":
            str(
                dataset_root.relative_to(
                    ROOT
                )
            ),
        "protocol_sha256":
            sha256_file(
                PROTOCOL_PATH
            ),
        "dataset_manifest_sha256":
            sha256_file(
                manifest_path
            ),
        "parquet_sha256":
            sha256_file(
                parquet_path
            ),
        "sample_manifest_sha256":
            sha256_file(
                sample_manifest_path
            ),
        "training_samples_sha256":
            sha256_file(
                npz_path
            ),
    }

    metadata_path = (
        OUTPUT_DIR
        / "metadata.json"
    )

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print("=== COMPLETE ===")
    print(
        "training data:",
        npz_path,
    )
    print(
        "sample manifest:",
        sample_manifest_path,
    )
    print(
        "metadata:",
        metadata_path,
    )
    print(
        "position counts:",
        actual_counts,
    )
    print(
        "matched target shape:",
        arrays[
            "target_matched_control"
        ].shape,
    )


if __name__ == "__main__":
    main()
