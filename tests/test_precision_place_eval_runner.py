from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_text(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_protocol_defaults_are_precision_place_v1():
    protocol = yaml.safe_load(read_text("configs/evaluation/precision_place_v1.yaml"))
    task = yaml.safe_load(read_text("configs/task/precision_place.yaml"))["task"]

    assert protocol["positions"]["ordered_x_m"] == [
        0.220,
        0.230,
        0.240,
        0.250,
        0.260,
    ]
    assert protocol["policy_noise_seeds"] == [
        20260920,
        20260921,
        20260922,
        20260923,
        20260924,
    ]
    assert protocol["rollout"]["frames"] == 406
    assert protocol["rollout"]["fps"] == 30
    assert protocol["variations"]["ids"] == [f"v{i:02d}" for i in range(20)]
    assert task["instruction"] == "Place the object inside the target region."


def test_position_type_uses_required_labels():
    source = read_text("scripts/precision_place_eval_common.py")

    assert 'return "training"' in source
    assert 'return "unseen_interpolation"' in source
    assert '"train_anchor"' not in source


def test_trial_columns_use_precision_place_metrics():
    source = read_text("scripts/precision_place_eval_common.py")

    for metric_name in [
        "benchmark_version",
        "contained",
        "released",
        "stable",
        "stable_duration_s",
        "final_x_error_mm",
        "final_y_error_mm",
        "final_xy_error_mm",
        "final_yaw_error_deg",
        "post_release_xy_excursion_mm",
    ]:
        assert metric_name in source

    for old_pick_metric in [
        "initial_object_z_m",
        "final_lift_m",
        "max_lift_m",
        "maximum_hold_frames",
    ]:
        assert old_pick_metric not in source


def test_common_runner_delegates_success_to_precision_adapter():
    source = read_text("scripts/precision_place_eval_common.py")

    assert "build_task_adapter(task=task, resources=resources)" in source
    assert "task_adapter.finalize()" in source
    assert "contained_released_stable" in source


def test_smolvla_uses_camera_rename_map():
    source = read_text("scripts/evaluate_smolvla_precision_place_v1.py")

    assert '"observation.images.top": "observation.images.camera1"' in source
    assert '"observation.images.wrist": "observation.images.camera2"' in source
    assert "outputs/train/smolvla_precision_place_v1/checkpoints/030000/pretrained_model" in source


def test_pi05_uses_same_resolved_checkpoint_for_policy_and_processors():
    source = read_text("scripts/evaluate_pi05_precision_place_v1.py")

    assert "outputs/train/pi05_precision_place_v1/checkpoints/030000/pretrained_model" in source
    assert "PI05Policy.from_pretrained(str(config.checkpoint))" in source
    assert "checkpoint=config.checkpoint" in source


def test_precision_runner_does_not_keep_old_pick_instruction():
    for relative_path in [
        "scripts/precision_place_eval_common.py",
        "scripts/evaluate_smolvla_precision_place_v1.py",
        "scripts/evaluate_pi05_precision_place_v1.py",
    ]:
        source = read_text(relative_path)
        assert "Pick up the object." not in source
