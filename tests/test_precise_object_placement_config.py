from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]

TASK_PATH = (
    ROOT
    / "configs/task/"
    "precise_object_placement.yaml"
)

SCENE_PATH = (
    ROOT
    / "configs/scene/"
    "precise_object_placement.yaml"
)


def load_yaml(path):
    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)


def test_task_identity():
    task = load_yaml(
        TASK_PATH
    )["task"]

    assert (
        task["id"]
        == "precise_object_placement"
    )

    assert (
        task["target_object_id"]
        == "box_50x50x30mm"
    )


def test_required_phases():
    task = load_yaml(
        TASK_PATH
    )["task"]

    phases = task[
        "phases"
    ][
        "ordered_names"
    ]

    expected = [
        "home",
        "pre_grasp",
        "grasp",
        "close",
        "lift",
        "transport",
        "pre_place",
        "place",
        "open",
        "retract",
        "hold",
    ]

    assert phases == expected


def test_scene_object_matches_task():
    task = load_yaml(
        TASK_PATH
    )["task"]

    scene = load_yaml(
        SCENE_PATH
    )["scene"]

    assert (
        scene["object"]["id"]
        == task["target_object_id"]
    )


def test_target_not_silently_fixed():
    scene = load_yaml(
        SCENE_PATH
    )["scene"]

    assert (
        scene["target"]["center_m"]
        is None
    )

    assert (
        scene["target"]["yaw_deg"]
        is None
    )


def test_success_thresholds_not_silently_fixed():
    task = load_yaml(
        TASK_PATH
    )["task"]

    success = task["success"]

    assert (
        success[
            "position_tolerance_m"
        ]
        is None
    )

    assert (
        success[
            "orientation_tolerance_deg"
        ]
        is None
    )

    assert (
        success[
            "stability_duration_s"
        ]
        is None
    )


def test_existing_base_scene_exists():
    scene = load_yaml(
        SCENE_PATH
    )["scene"]

    base = (
        ROOT
        / scene[
            "base_scene"
        ][
            "config"
        ]
    )

    assert base.is_file()
