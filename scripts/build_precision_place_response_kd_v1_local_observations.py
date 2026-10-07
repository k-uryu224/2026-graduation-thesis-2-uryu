#!/usr/bin/env python3

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = (
    ROOT
    / "configs/training/"
    "precision_place_response_kd_v1_protocol.json"
)

SOURCE_PATH = (
    ROOT
    / "results/precision_place_kd_v1/"
    "training_data/training_samples.npz"
)

VARIATION_PATH = (
    ROOT
    / "configs/trajectory/"
    "precision_place_variations_v1.json"
)

EVAL_PROTOCOL_PATH = (
    ROOT
    / "configs/evaluation/"
    "precision_place_v2_no_msaa.yaml"
)

COMMON_PATH = (
    ROOT
    / "scripts/precision_place_eval_common.py"
)

OUTPUT_DIR = (
    ROOT
    / "results/precision_place_response_kd_v1/"
    "local_observations"
)

OUTPUT_NPZ = OUTPUT_DIR / "local_observations.npz"
MANIFEST_PATH = OUTPUT_DIR / "sample_manifest.csv"
METADATA_PATH = OUTPUT_DIR / "metadata.json"

POSITIONS = [
    ("x_m005", 0.255),
    ("anchor", 0.260),
    ("x_p005", 0.265),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(
        name,
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Cannot load module: {path}"
        )

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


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

    local = protocol[
        "local_response_design"
    ]

    expected_positions = [
        float(x)
        for x in local["positions_m"]
    ]

    if expected_positions != [
        0.255,
        0.260,
        0.265,
    ]:
        raise RuntimeError(
            "Unexpected frozen local positions."
        )

    expected_variations = [
        f"v{i:02d}"
        for i in range(20)
    ]

    if (
        list(local["variation_ids"])
        != expected_variations
    ):
        raise RuntimeError(
            "Unexpected frozen variation IDs."
        )

    source = np.load(
        SOURCE_PATH,
        allow_pickle=False,
    )

    required = {
        "object_x_m",
        "variation_ids",
        "observation_state",
        "observation_images_top",
        "observation_images_wrist",
        "target_matched_control",
    }

    missing = required - set(source.files)

    if missing:
        raise RuntimeError(
            f"Missing source arrays: {missing}"
        )

    source_x = np.asarray(
        source["object_x_m"],
        dtype=np.float64,
    )

    source_var = np.asarray(
        source["variation_ids"]
    ).astype(str)

    anchor_indices = {}

    for variation_id in expected_variations:
        indices = np.where(
            np.isclose(
                source_x,
                0.260,
                atol=1e-9,
            )
            & (
                source_var
                == variation_id
            )
        )[0]

        if len(indices) != 1:
            raise RuntimeError(
                "Expected one source anchor for "
                f"{variation_id}, got {indices}"
            )

        anchor_indices[
            variation_id
        ] = int(indices[0])

    expected_anchor_indices = list(
        range(40, 60)
    )

    actual_anchor_indices = [
        anchor_indices[v]
        for v in expected_variations
    ]

    if (
        actual_anchor_indices
        != expected_anchor_indices
    ):
        raise RuntimeError(
            "Frozen source anchor mapping changed: "
            f"{actual_anchor_indices}"
        )

    variations_payload = json.loads(
        VARIATION_PATH.read_text(
            encoding="utf-8"
        )
    )

    variations = list(
        variations_payload["variations"]
    )

    if [
        str(v["id"])
        for v in variations
    ] != expected_variations:
        raise RuntimeError(
            "Variation fixture differs from "
            "frozen v00-v19 order."
        )

    eval_protocol = yaml.safe_load(
        EVAL_PROTOCOL_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        eval_protocol["id"]
        != "precision_place_eval_v2_no_msaa"
    ):
        raise RuntimeError(
            "Unexpected evaluation protocol."
        )

    if int(
        eval_protocol["render"]["offsamples"]
    ) != 0:
        raise RuntimeError(
            "Expected no-MSAA rendering."
        )

    common = load_module(
        "precision_place_response_local_common",
        COMMON_PATH,
    )

    gen = common.load_script_module(
        "precision_place_response_local_gen",
        common.GENERATOR_PATH,
    )

    physics = common.load_script_module(
        "precision_place_response_local_physics",
        common.PHYSICS_PATH,
    )

    task = common.load_yaml(
        ROOT
        / eval_protocol["task"]["path"]
    )["task"]

    dataset_config = common.load_yaml(
        ROOT
        / eval_protocol["dataset"]["path"]
    )

    if (
        task["instruction"]
        != protocol["task"]["instruction"]
    ):
        raise RuntimeError(
            "Task instruction mismatch."
        )

    model = mujoco.MjModel.from_xml_path(
        str(
            ROOT
            / eval_protocol[
                "scene"
            ]["path"]
        )
    )

    model.vis.quality.offsamples = 0

    data = mujoco.MjData(model)

    renderer = mujoco.Renderer(
        model,
        height=int(
            dataset_config[
                "images"
            ]["height"]
        ),
        width=int(
            dataset_config[
                "images"
            ]["width"]
        ),
    )

    top_key = (
        dataset_config[
            "cameras"
        ]["top"]["lerobot_key"]
    )

    wrist_key = (
        dataset_config[
            "cameras"
        ]["wrist"]["lerobot_key"]
    )

    object_xs = []
    position_ids = []
    variation_ids = []
    anchor_source_indices = []

    states = []
    top_images = []
    wrist_images = []
    matched_targets = []

    manifest_rows = []

    max_anchor_state_diff = 0.0
    max_cross_x_state_diff = 0.0

    try:
        for (
            position_id,
            object_x,
        ) in POSITIONS:
            for variation in variations:
                variation_id = str(
                    variation["id"]
                )

                source_index = (
                    anchor_indices[
                        variation_id
                    ]
                )

                common.setup_initial_state(
                    gen=gen,
                    physics=physics,
                    model=model,
                    data=data,
                    task=task,
                    variation=variation,
                    object_x=float(object_x),
                )

                observation = (
                    common.render_observation(
                        gen=gen,
                        model=model,
                        data=data,
                        renderer=renderer,
                        dataset_config=(
                            dataset_config
                        ),
                    )
                )

                state = np.asarray(
                    observation[
                        "observation.state"
                    ],
                    dtype=np.float32,
                ).copy()

                top = np.asarray(
                    observation[top_key],
                    dtype=np.uint8,
                ).copy()

                wrist = np.asarray(
                    observation[wrist_key],
                    dtype=np.uint8,
                ).copy()

                source_state = np.asarray(
                    source[
                        "observation_state"
                    ][source_index],
                    dtype=np.float32,
                )

                state_diff = float(
                    np.max(
                        np.abs(
                            state
                            - source_state
                        )
                    )
                )

                max_cross_x_state_diff = max(
                    max_cross_x_state_diff,
                    state_diff,
                )

                if position_id == "anchor":
                    max_anchor_state_diff = max(
                        max_anchor_state_diff,
                        state_diff,
                    )

                if state_diff > 1e-6:
                    raise RuntimeError(
                        "Robot initial-state mismatch: "
                        f"{position_id=} "
                        f"{variation_id=} "
                        f"{state_diff=:.9g}"
                    )

                object_xs.append(
                    float(object_x)
                )

                position_ids.append(
                    position_id
                )

                variation_ids.append(
                    variation_id
                )

                anchor_source_indices.append(
                    source_index
                )

                states.append(state)
                top_images.append(top)
                wrist_images.append(wrist)

                matched_targets.append(
                    np.asarray(
                        source[
                            "target_matched_control"
                        ][source_index],
                        dtype=np.float32,
                    ).copy()
                )

                manifest_rows.append({
                    "sample_index":
                        len(
                            manifest_rows
                        ),
                    "position_id":
                        position_id,
                    "object_x_m":
                        f"{object_x:.3f}",
                    "variation_id":
                        variation_id,
                    "anchor_source_sample_index":
                        source_index,
                    "state_max_abs_diff_vs_anchor":
                        f"{state_diff:.12g}",
                })

                print(
                    f"[{len(manifest_rows):02d}/60] "
                    f"{position_id:6s} "
                    f"x={object_x:.3f} "
                    f"{variation_id} "
                    f"state_diff={state_diff:.3e}"
                )
    finally:
        renderer.close()

    arrays = {
        "object_x_m":
            np.asarray(
                object_xs,
                dtype=np.float32,
            ),

        "position_ids":
            np.asarray(
                position_ids,
                dtype="<U6",
            ),

        "variation_ids":
            np.asarray(
                variation_ids,
                dtype="<U3",
            ),

        "anchor_source_sample_indices":
            np.asarray(
                anchor_source_indices,
                dtype=np.int64,
            ),

        "observation_state":
            np.stack(
                states,
                axis=0,
            ).astype(np.float32),

        "observation_images_top":
            np.stack(
                top_images,
                axis=0,
            ).astype(np.uint8),

        "observation_images_wrist":
            np.stack(
                wrist_images,
                axis=0,
            ).astype(np.uint8),

        "target_local_matched_control":
            np.stack(
                matched_targets,
                axis=0,
            ).astype(np.float32),
    }

    if arrays[
        "observation_state"
    ].shape != (60, 6):
        raise RuntimeError(
            "Unexpected state shape: "
            f"{arrays['observation_state'].shape}"
        )

    if arrays[
        "target_local_matched_control"
    ].shape != (60, 50, 6):
        raise RuntimeError(
            "Unexpected matched target shape: "
            f"{arrays['target_local_matched_control'].shape}"
        )

    if not np.isfinite(
        arrays[
            "observation_state"
        ]
    ).all():
        raise RuntimeError(
            "Non-finite observation state."
        )

    if not np.isfinite(
        arrays[
            "target_local_matched_control"
        ]
    ).all():
        raise RuntimeError(
            "Non-finite matched target."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    np.savez_compressed(
        OUTPUT_NPZ,
        **arrays,
    )

    with MANIFEST_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_index",
                "position_id",
                "object_x_m",
                "variation_id",
                "anchor_source_sample_index",
                "state_max_abs_diff_vs_anchor",
            ],
        )
        writer.writeheader()
        writer.writerows(
            manifest_rows
        )

    git_commit = subprocess.check_output(
        [
            "git",
            "rev-parse",
            "HEAD",
        ],
        cwd=ROOT,
        text=True,
    ).strip()

    metadata = {
        "artifact":
            "precision_place_response_kd_v1_local_observations",

        "source_git_commit":
            git_commit,

        "protocol":
            str(
                PROTOCOL_PATH.relative_to(
                    ROOT
                )
            ),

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

        "variation_fixture":
            str(
                VARIATION_PATH.relative_to(
                    ROOT
                )
            ),

        "variation_fixture_sha256":
            sha256_file(
                VARIATION_PATH
            ),

        "positions_m":
            [
                0.255,
                0.260,
                0.265,
            ],

        "position_ids":
            [
                "x_m005",
                "anchor",
                "x_p005",
            ],

        "variation_ids":
            expected_variations,

        "sample_count":
            60,

        "samples_per_position":
            20,

        "render_offsamples":
            0,

        "anchor_source_indices":
            [
                40,
                59,
            ],

        "max_anchor_state_diff":
            max_anchor_state_diff,

        "max_cross_x_state_diff":
            max_cross_x_state_diff,

        "output_shapes": {
            key:
                list(value.shape)
            for key, value
            in arrays.items()
        },

        "output_dtypes": {
            key:
                str(value.dtype)
            for key, value
            in arrays.items()
        },
    }

    METADATA_PATH.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print()
    print(
        "LOCAL OBSERVATION BUILD COMPLETE"
    )
    print(
        "samples:",
        len(
            arrays["object_x_m"]
        ),
    )
    print(
        "state shape:",
        arrays[
            "observation_state"
        ].shape,
    )
    print(
        "top shape:",
        arrays[
            "observation_images_top"
        ].shape,
    )
    print(
        "wrist shape:",
        arrays[
            "observation_images_wrist"
        ].shape,
    )
    print(
        "matched target shape:",
        arrays[
            "target_local_matched_control"
        ].shape,
    )
    print(
        "max anchor state diff:",
        f"{max_anchor_state_diff:.3e}",
    )
    print(
        "max cross-x state diff:",
        f"{max_cross_x_state_diff:.3e}",
    )
    print(
        "saved:",
        OUTPUT_NPZ,
    )


if __name__ == "__main__":
    main()
