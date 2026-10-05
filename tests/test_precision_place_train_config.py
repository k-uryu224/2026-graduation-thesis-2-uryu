import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]

PROTOCOL_PATH = ROOT / "configs/dataset/precision_place_train_v1.yaml"

PROTOCOL_V2_NO_MSAA_PATH = ROOT / "configs/dataset/precision_place_train_v2_no_msaa.yaml"

PRECISION_VARIATIONS_PATH = ROOT / "configs/trajectory/precision_place_variations_v1.json"

SOURCE_VARIATIONS_PATH = ROOT / "configs/trajectory/grasp_variations_v1.json"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_precision_place_train_v1_is_frozen() -> None:
    protocol = load_yaml(PROTOCOL_PATH)

    assert protocol["version"] == 1
    assert protocol["id"] == "precision_place_train_v1"
    assert protocol["frozen"] is True

    assert protocol["task_config"]["path"] == ("configs/task/precision_place.yaml")

    assert protocol["dataset_config"]["path"] == (
        "configs/dataset/so101_precision_place_top_wrist.yaml"
    )

    assert protocol["variation_fixture"]["path"] == (
        "configs/trajectory/precision_place_variations_v1.json"
    )

    assert protocol["variation_fixture"]["count"] == 20
    assert protocol["variation_fixture"]["ids"] == "v00-v19"


def test_precision_place_train_positions_are_frozen() -> None:
    protocol = load_yaml(PROTOCOL_PATH)

    assert protocol["train"]["source_positions_m"] == [
        [0.220, 0.0, 0.065],
        [0.240, 0.0, 0.065],
        [0.260, 0.0, 0.065],
    ]

    assert protocol["train"]["episodes_per_position"] == 20
    assert protocol["train"]["total_episodes"] == 60

    assert protocol["evaluation"]["unseen_interpolation_source_positions_m"] == [
        [0.230, 0.0, 0.065],
        [0.250, 0.0, 0.065],
    ]

    assert protocol["evaluation"]["excluded_from_training"] is True

    train_positions = {tuple(position) for position in protocol["train"]["source_positions_m"]}

    evaluation_positions = {
        tuple(position)
        for position in protocol["evaluation"]["unseen_interpolation_source_positions_m"]
    }

    assert train_positions.isdisjoint(evaluation_positions)


def test_precision_place_variations_match_original_fixture() -> None:
    precision = load_json(PRECISION_VARIATIONS_PATH)

    source = load_json(SOURCE_VARIATIONS_PATH)

    assert precision["id"] == ("precision_place_variations_v1")

    # No resampling or result-dependent variation changes.
    assert precision["sampling"] == source["sampling"]
    assert precision["joint_order"] == source["joint_order"]
    assert precision["ranges"] == source["ranges"]
    assert precision["variations"] == source["variations"]

    expected_ids = [f"v{i:02d}" for i in range(20)]

    assert [variation["id"] for variation in precision["variations"]] == expected_ids


def test_precision_place_episode_count_is_exact_product() -> None:
    protocol = load_yaml(PROTOCOL_PATH)
    variations = load_json(PRECISION_VARIATIONS_PATH)

    position_count = len(protocol["train"]["source_positions_m"])

    variation_count = len(variations["variations"])

    assert position_count == 3
    assert variation_count == 20

    assert position_count * variation_count == protocol["train"]["total_episodes"] == 60


def test_precision_place_training_execution_contract() -> None:
    protocol = load_yaml(PROTOCOL_PATH)

    assert protocol["target"]["use_frozen_task_config"] is True

    assert protocol["scripted_controller_calibration"]["command_offset_m"] == [
        0.012,
        0.0,
        0.0,
    ]

    note = protocol["scripted_controller_calibration"]["note"]

    assert "not part of the formal success criterion" in note

    assert protocol["episode"] == {
        "fps": 30,
        "expected_frame_count": 406,
    }

    assert protocol["formal_validation"] == {
        "task_adapter": "precision_place",
        "require_success_before_save": True,
    }


def test_precision_place_train_v1_keeps_scene_render_default() -> None:
    protocol = load_yaml(PROTOCOL_PATH)

    assert "render" not in protocol


def test_precision_place_train_v2_no_msaa_matches_v1_except_render() -> None:
    v1 = load_yaml(PROTOCOL_PATH)
    v2 = load_yaml(PROTOCOL_V2_NO_MSAA_PATH)

    assert v2["version"] == 2
    assert v2["id"] == "precision_place_train_v2_no_msaa"
    assert v2["frozen"] is True
    assert v2["render"] == {
        "offsamples": 0,
    }

    for key in [
        "task_config",
        "dataset_config",
        "variation_fixture",
        "train",
        "evaluation",
        "target",
        "scripted_controller_calibration",
        "episode",
        "formal_validation",
    ]:
        assert v2[key] == v1[key]


def test_precision_place_v2_keeps_formal_success_and_scripted_offset_scope() -> None:
    protocol = load_yaml(PROTOCOL_V2_NO_MSAA_PATH)
    task = load_yaml(ROOT / protocol["task_config"]["path"])["task"]

    assert task["success"]["metric"] == "contained_released_stable"
    assert task["success"]["stability"]["duration_s"] == 2.0
    assert protocol["formal_validation"] == {
        "task_adapter": "precision_place",
        "require_success_before_save": True,
    }
    assert protocol["scripted_controller_calibration"]["command_offset_m"] == [
        0.012,
        0.0,
        0.0,
    ]
    assert "not part of the formal success criterion" in (
        protocol["scripted_controller_calibration"]["note"]
    )
