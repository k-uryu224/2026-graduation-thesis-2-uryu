from pathlib import Path

from so101_vla_response.dataset import (
    load_lerobot_dataset_config,
)

CONFIG_DIR = Path("configs/dataset")

PICK_CONFIG = CONFIG_DIR / "so101_top_wrist.yaml"

PLACE_CONFIG = CONFIG_DIR / "so101_precision_place_top_wrist.yaml"


def test_precision_place_dataset_task():
    config = load_lerobot_dataset_config(PLACE_CONFIG)

    assert config["fps"] == 30

    assert config["task"] == ("Place the object inside the target region.")


def test_precision_place_observation_action_schema_matches_pick():
    pick = load_lerobot_dataset_config(PICK_CONFIG)

    place = load_lerobot_dataset_config(PLACE_CONFIG)

    for key in (
        "robot_type",
        "fps",
        "images",
        "cameras",
        "state",
        "action",
    ):
        assert place[key] == pick[key]

    assert place["task"] != pick["task"]


def test_precision_place_has_two_cameras():
    config = load_lerobot_dataset_config(PLACE_CONFIG)

    assert set(config["cameras"]) == {
        "top",
        "wrist",
    }


def test_precision_place_state_and_action_are_six_dimensional():
    config = load_lerobot_dataset_config(PLACE_CONFIG)

    assert len(config["state"]["names"]) == 6

    assert len(config["action"]["names"]) == 6
