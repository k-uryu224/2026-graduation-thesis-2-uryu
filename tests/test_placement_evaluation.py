import math

import pytest

from so101_vla_response.configuration import load_section
from so101_vla_response.evaluation.placement import (
    PlacementObservation,
    PlacementSpec,
    PlacementSuccessEvaluator,
    symmetry_aware_yaw_error_deg,
)


def _spec() -> PlacementSpec:
    return PlacementSpec(
        object_footprint_m=(0.05, 0.05),
        target_footprint_m=(0.06, 0.06),
        stability_duration_s=2.0,
        yaw_symmetry_deg=90.0,
    )


def _obs(
    time_s: float,
    *,
    x: float = 0.280,
    y: float = 0.0,
    yaw_deg: float = 0.0,
    released: bool = True,
) -> PlacementObservation:
    return PlacementObservation(
        time_s=time_s,
        object_xy_m=(x, y),
        object_yaw_rad=math.radians(yaw_deg),
        target_xy_m=(0.280, 0.0),
        target_yaw_rad=0.0,
        released=released,
    )


def test_precision_place_config_loads() -> None:
    config = load_section(
        "configs/task/precision_place.yaml",
        "task",
    ).root

    assert config["target"]["center_m"] == [
        0.280,
        0.0,
        0.065,
    ]

    assert config["success"]["object_footprint_m"] == [
        0.05,
        0.05,
    ]

    assert config["success"]["target_footprint_m"] == [
        0.06,
        0.06,
    ]

    assert (
        config["success"]["stability"]["duration_s"]
        == 2.0
    )


def test_centered_box_is_contained() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    metrics = evaluator.update(
        _obs(0.0)
    )

    assert metrics.contained is True
    assert metrics.released is True
    assert metrics.stable is False
    assert metrics.success is False
    assert metrics.final_xy_error_mm == pytest.approx(0.0)


def test_five_mm_offset_is_boundary_success_at_zero_yaw() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    metrics = evaluator.update(
        _obs(
            0.0,
            x=0.285,
        )
    )

    assert metrics.contained is True


def test_more_than_five_mm_offset_fails() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    metrics = evaluator.update(
        _obs(
            0.0,
            x=0.285001,
        )
    )

    assert metrics.contained is False


def test_yaw_and_translation_are_coupled() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    centered = evaluator.update(
        _obs(
            0.0,
            yaw_deg=10.0,
        )
    )

    assert centered.contained is True

    evaluator.reset()

    translated = evaluator.update(
        _obs(
            0.0,
            x=0.282,
            yaw_deg=10.0,
        )
    )

    assert translated.contained is False


def test_square_yaw_uses_ninety_degree_symmetry() -> None:
    assert symmetry_aware_yaw_error_deg(
        math.radians(90.0),
        0.0,
        symmetry_deg=90.0,
    ) == pytest.approx(0.0)

    assert symmetry_aware_yaw_error_deg(
        math.radians(100.0),
        0.0,
        symmetry_deg=90.0,
    ) == pytest.approx(10.0)


def test_success_requires_two_seconds() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    assert evaluator.update(
        _obs(3.0)
    ).success is False

    assert evaluator.update(
        _obs(4.9)
    ).success is False

    final = evaluator.update(
        _obs(5.0)
    )

    assert final.stable is True
    assert final.success is True
    assert final.stable_duration_s == pytest.approx(2.0)


def test_not_released_resets_stability() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    evaluator.update(
        _obs(0.0)
    )

    interrupted = evaluator.update(
        _obs(
            1.5,
            released=False,
        )
    )

    assert interrupted.stable_duration_s == pytest.approx(
        0.0
    )

    restarted = evaluator.update(
        _obs(2.0)
    )

    assert restarted.stable_duration_s == pytest.approx(
        0.0
    )

    final = evaluator.update(
        _obs(4.0)
    )

    assert final.success is True


def test_leaving_target_resets_success() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    evaluator.update(
        _obs(0.0)
    )

    assert evaluator.update(
        _obs(2.0)
    ).success is True

    failed = evaluator.update(
        _obs(
            2.1,
            x=0.286,
        )
    )

    assert failed.success is False


def test_settle_motion_reports_max_xy_excursion() -> None:
    evaluator = PlacementSuccessEvaluator(_spec())

    evaluator.update(
        _obs(0.0)
    )

    metrics = evaluator.update(
        _obs(
            1.0,
            x=0.283,
            y=0.004,
        )
    )

    assert metrics.post_release_xy_excursion_mm == pytest.approx(5.0)


def test_precision_place_benchmark_freeze_regression() -> None:
    config = load_section(
        "configs/task/precision_place.yaml",
        "task",
    ).root

    assert config["benchmark"] == {
        "version": "v1",
        "frozen": True,
        "scope": "target_geometry_and_success_criterion",
    }

    assert config["target"]["center_m"] == [
        0.280,
        0.0,
        0.065,
    ]

    assert config["target"]["yaw_deg"] == 0.0

    assert config["target"]["region_size_m"] == [
        0.060,
        0.060,
    ]

    assert (
        config["target"]["status"]
        == "frozen_before_policy_evaluation"
    )

    success = config["success"]

    assert success["object_footprint_m"] == [
        0.050,
        0.050,
    ]

    assert success["target_footprint_m"] == [
        0.060,
        0.060,
    ]

    assert (
        success["containment"]["method"]
        == "all_footprint_corners_inside_target"
    )

    assert success["release"]["required"] is True

    assert success["stability"]["required"] is True

    assert (
        success["stability"]["duration_s"]
        == 2.0
    )

    assert (
        success["stability"]["method"]
        == "containment_maintained_after_release"
    )

    assert success["yaw_symmetry_deg"] == 90.0

    assert (
        success["status"]
        == "frozen_before_policy_evaluation"
    )
