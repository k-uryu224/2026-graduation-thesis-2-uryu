from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        if suffix == ".json":
            return json.load(f)

        if suffix in {".yaml", ".yml"}:
            data = yaml.safe_load(f)
            if not isinstance(data, dict):
                raise ValueError(
                    f"Expected mapping in {path}"
                )
            return data

    raise ValueError(
        f"Unsupported config format: {path}"
    )


def _resolve(
    value: str,
) -> Path:
    path = Path(value)

    if not path.is_absolute():
        path = REPO_ROOT / path

    return path.resolve()


def _require_file(
    value: str,
) -> Path:
    path = _resolve(value)

    if not path.is_file():
        raise FileNotFoundError(path)

    return path


def _dataset_root(
    value: str,
) -> Path:
    return _resolve(value)


def _feature_dim(
    training: dict[str, Any],
    group: str,
    feature_name: str,
) -> int:
    feature = training[
        "policy"
    ][
        group
    ][
        feature_name
    ]

    shape = feature[
        "shape"
    ]

    if len(shape) != 1:
        raise ValueError(
            f"Expected 1-D feature shape: "
            f"{feature_name}={shape}"
        )

    return int(shape[0])


def validate_benchmark(
    manifest_path: str | Path,
) -> dict[str, Any]:
    manifest_path = _require_file(
        str(manifest_path)
    )

    manifest = _load(
        manifest_path
    )

    benchmark = manifest[
        "benchmark"
    ]

    if benchmark[
        "schema_version"
    ] != 1:
        raise ValueError(
            "Unsupported benchmark schema."
        )

    components = manifest[
        "components"
    ]

    task_path = _require_file(
        components[
            "task_config"
        ]
    )

    scene_path = _require_file(
        components[
            "scene_config"
        ]
    )

    _require_file(
        components[
            "dataset_generator"
        ]
    )

    task = _load(
        task_path
    )["task"]

    scene = _load(
        scene_path
    )["scene"]

    dataset = manifest[
        "dataset"
    ]

    if (
        task[
            "instruction"
        ]
        != benchmark[
            "instruction"
        ]
    ):
        raise ValueError(
            "Benchmark/task instruction mismatch."
        )

    if (
        task[
            "target_object_id"
        ]
        != scene[
            "object"
        ][
            "id"
        ]
    ):
        raise ValueError(
            "Task target object and scene "
            "object do not match."
        )

    timing = task[
        "phases"
    ][
        "timing"
    ]

    if (
        float(
            timing[
                "rate_hz"
            ]
        )
        != float(
            dataset[
                "recording_hz"
            ]
        )
    ):
        raise ValueError(
            "Task/dataset rate mismatch."
        )

    if (
        int(
            timing[
                "total_frames"
            ]
        )
        != int(
            dataset[
                "frames_per_episode"
            ]
        )
    ):
        raise ValueError(
            "Task/dataset frame mismatch."
        )

    if (
        float(
            timing[
                "total_duration_s"
            ]
        )
        != float(
            dataset[
                "episode_duration_s"
            ]
        )
    ):
        raise ValueError(
            "Task/dataset duration mismatch."
        )

    positions = [
        float(x)
        for x in dataset[
            "training_object_x_m"
        ]
    ]

    variations_per_position = int(
        dataset[
            "variations_per_position"
        ]
    )

    expected_episodes = (
        len(positions)
        * variations_per_position
    )

    if (
        expected_episodes
        != int(
            dataset[
                "total_episodes"
            ]
        )
    ):
        raise ValueError(
            "Dataset episode count mismatch."
        )

    policy_specs = manifest[
        "training"
    ][
        "policies"
    ]

    loaded_training = {}

    for name, spec in (
        policy_specs.items()
    ):
        path = _require_file(
            spec[
                "config"
            ]
        )

        loaded_training[name] = (
            _load(path)
        )

    smol = loaded_training[
        "smolvla"
    ]

    pi05 = loaded_training[
        "pi05"
    ]

    expected_repo_id = dataset[
        "repo_id"
    ]

    for name, training in (
        loaded_training.items()
    ):
        actual_repo_id = (
            training[
                "dataset"
            ][
                "repo_id"
            ]
        )

        if (
            actual_repo_id
            != expected_repo_id
        ):
            raise ValueError(
                f"{name}: dataset repo_id "
                f"mismatch: {actual_repo_id}"
            )

        actual_root = (
            _dataset_root(
                training[
                    "dataset"
                ][
                    "root"
                ]
            )
        )

        expected_root = (
            _dataset_root(
                dataset[
                    "root"
                ]
            )
        )

        if (
            actual_root
            != expected_root
        ):
            raise ValueError(
                f"{name}: dataset root mismatch."
            )

    if (
        int(
            smol[
                "seed"
            ]
        )
        != int(
            pi05[
                "seed"
            ]
        )
    ):
        raise ValueError(
            "Training seed mismatch."
        )

    if (
        int(
            smol[
                "steps"
            ]
        )
        != int(
            pi05[
                "steps"
            ]
        )
    ):
        raise ValueError(
            "Training step mismatch."
        )

    expected_state_dim = int(
        dataset[
            "state_dim"
        ]
    )

    expected_action_dim = int(
        dataset[
            "action_dim"
        ]
    )

    for name, training in (
        loaded_training.items()
    ):
        state_dim = _feature_dim(
            training,
            "input_features",
            "observation.state",
        )

        action_dim = _feature_dim(
            training,
            "output_features",
            "action",
        )

        if (
            state_dim
            != expected_state_dim
        ):
            raise ValueError(
                f"{name}: state dimension "
                f"mismatch."
            )

        if (
            action_dim
            != expected_action_dim
        ):
            raise ValueError(
                f"{name}: action dimension "
                f"mismatch."
            )

    if (
        smol[
            "output_dir"
        ]
        == pi05[
            "output_dir"
        ]
    ):
        raise ValueError(
            "Training output directories "
            "must be different."
        )

    warnings = []

    legacy_path = (
        manifest.get(
            "legacy_reference",
            {}
        ).get(
            "dataset_config"
        )
    )

    if legacy_path:
        legacy = _load(
            _require_file(
                legacy_path
            )
        )[
            "dataset"
        ]

        legacy_offsets = (
            legacy[
                "object_offsets_m"
            ][
                "training"
            ]
        )

        baseline_x = float(
            scene[
                "object"
            ][
                "baseline_pose"
            ][
                "position_m"
            ][0]
        )

        legacy_positions = [
            round(
                baseline_x
                + float(offset),
                6,
            )
            for offset
            in legacy_offsets
        ]

        effective_positions = [
            round(x, 6)
            for x in positions
        ]

        if (
            legacy_positions
            != effective_positions
        ):
            warnings.append(
                "Legacy dataset config uses "
                f"{legacy_positions}, while this "
                "benchmark uses "
                f"{effective_positions}."
            )

    scene_offsets = (
        scene.get(
            "perturbation",
            {}
        ).get(
            "training_offsets_m"
        )
    )

    if scene_offsets:
        baseline_x = float(
            scene[
                "object"
            ][
                "baseline_pose"
            ][
                "position_m"
            ][0]
        )

        scene_positions = [
            round(
                baseline_x
                + float(offset),
                6,
            )
            for offset
            in scene_offsets
        ]

        effective_positions = [
            round(x, 6)
            for x in positions
        ]

        if (
            scene_positions
            != effective_positions
        ):
            warnings.append(
                "Legacy scene perturbation uses "
                f"{scene_positions}, while this "
                "benchmark uses "
                f"{effective_positions}."
            )

    return {
        "benchmark_id":
            benchmark[
                "id"
            ],
        "task_id":
            task[
                "id"
            ],
        "scene_id":
            scene[
                "id"
            ],
        "dataset_repo_id":
            expected_repo_id,
        "training_positions_m":
            positions,
        "variations_per_position":
            variations_per_position,
        "total_episodes":
            expected_episodes,
        "recording_hz":
            int(
                dataset[
                    "recording_hz"
                ]
            ),
        "frames_per_episode":
            int(
                dataset[
                    "frames_per_episode"
                ]
            ),
        "training_seed":
            int(
                smol[
                    "seed"
                ]
            ),
        "training_steps":
            int(
                smol[
                    "steps"
                ]
            ),
        "state_dim":
            expected_state_dim,
        "action_dim":
            expected_action_dim,
        "policies":
            sorted(
                loaded_training
            ),
        "warnings":
            warnings,
    }
