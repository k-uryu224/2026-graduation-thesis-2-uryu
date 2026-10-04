"""Geometry and temporal success evaluation for precision placement."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


class PlacementEvaluationError(ValueError):
    """Raised when placement evaluation inputs are invalid."""


@dataclass(frozen=True)
class PlacementSpec:
    """Fixed benchmark specification for a planar placement task."""

    object_footprint_m: tuple[float, float]
    target_footprint_m: tuple[float, float]
    stability_duration_s: float
    yaw_symmetry_deg: float = 90.0
    numerical_tolerance_m: float = 1e-9

    def __post_init__(self) -> None:
        _require_positive_pair(
            self.object_footprint_m,
            "object_footprint_m",
        )
        _require_positive_pair(
            self.target_footprint_m,
            "target_footprint_m",
        )

        if self.stability_duration_s <= 0.0:
            raise PlacementEvaluationError(
                "stability_duration_s must be > 0"
            )

        if not 0.0 < self.yaw_symmetry_deg <= 360.0:
            raise PlacementEvaluationError(
                "yaw_symmetry_deg must be in (0, 360]"
            )

        if self.numerical_tolerance_m < 0.0:
            raise PlacementEvaluationError(
                "numerical_tolerance_m must be >= 0"
            )


@dataclass(frozen=True)
class PlacementObservation:
    """One placement-evaluation observation."""

    time_s: float

    object_xy_m: tuple[float, float]
    object_yaw_rad: float

    target_xy_m: tuple[float, float]
    target_yaw_rad: float

    released: bool


@dataclass(frozen=True)
class PlacementMetrics:
    """Evaluation result for the latest observation."""

    success: bool

    contained: bool
    released: bool
    stable: bool
    stable_duration_s: float

    final_x_error_mm: float
    final_y_error_mm: float
    final_xy_error_mm: float
    final_yaw_error_deg: float

    post_release_xy_excursion_mm: float

    corners_target_frame_m: tuple[
        tuple[float, float],
        ...
    ]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlacementSuccessEvaluator:
    """Evaluate Contained AND Released AND Stable over time."""

    def __init__(self, spec: PlacementSpec) -> None:
        self.spec = spec

        self._stable_since_s: float | None = None
        self._settle_reference_xy_m: (
            tuple[float, float] | None
        ) = None
        self._max_settle_motion_m = 0.0
        self._last_time_s: float | None = None

    def reset(self) -> None:
        self._stable_since_s = None
        self._settle_reference_xy_m = None
        self._max_settle_motion_m = 0.0
        self._last_time_s = None

    def update(
        self,
        observation: PlacementObservation,
    ) -> PlacementMetrics:
        if (
            self._last_time_s is not None
            and observation.time_s < self._last_time_s
        ):
            raise PlacementEvaluationError(
                "observation time must be monotonic"
            )

        self._last_time_s = observation.time_s

        corners = footprint_corners_in_target_frame(
            object_xy_m=observation.object_xy_m,
            object_yaw_rad=observation.object_yaw_rad,
            object_footprint_m=self.spec.object_footprint_m,
            target_xy_m=observation.target_xy_m,
            target_yaw_rad=observation.target_yaw_rad,
        )

        contained = corners_inside_target(
            corners,
            target_footprint_m=self.spec.target_footprint_m,
            tolerance_m=self.spec.numerical_tolerance_m,
        )

        x_error_m, y_error_m = point_in_target_frame(
            point_xy_m=observation.object_xy_m,
            target_xy_m=observation.target_xy_m,
            target_yaw_rad=observation.target_yaw_rad,
        )

        xy_error_m = math.hypot(
            x_error_m,
            y_error_m,
        )

        yaw_error_deg = symmetry_aware_yaw_error_deg(
            observation.object_yaw_rad,
            observation.target_yaw_rad,
            symmetry_deg=self.spec.yaw_symmetry_deg,
        )

        valid_stability_frame = (
            contained and observation.released
        )

        if valid_stability_frame:
            if self._stable_since_s is None:
                self._stable_since_s = observation.time_s
                self._settle_reference_xy_m = (
                    observation.object_xy_m
                )
                self._max_settle_motion_m = 0.0

            assert self._settle_reference_xy_m is not None

            settle_motion_m = math.hypot(
                observation.object_xy_m[0]
                - self._settle_reference_xy_m[0],
                observation.object_xy_m[1]
                - self._settle_reference_xy_m[1],
            )

            self._max_settle_motion_m = max(
                self._max_settle_motion_m,
                settle_motion_m,
            )

            stable_duration_s = (
                observation.time_s
                - self._stable_since_s
            )

        else:
            self._stable_since_s = None
            self._settle_reference_xy_m = None
            self._max_settle_motion_m = 0.0
            stable_duration_s = 0.0

        stable = (
            valid_stability_frame
            and stable_duration_s
            >= self.spec.stability_duration_s
        )

        success = (
            contained
            and observation.released
            and stable
        )

        return PlacementMetrics(
            success=success,
            contained=contained,
            released=observation.released,
            stable=stable,
            stable_duration_s=stable_duration_s,
            final_x_error_mm=x_error_m * 1000.0,
            final_y_error_mm=y_error_m * 1000.0,
            final_xy_error_mm=xy_error_m * 1000.0,
            final_yaw_error_deg=yaw_error_deg,
            post_release_xy_excursion_mm=(
                self._max_settle_motion_m * 1000.0
            ),
            corners_target_frame_m=corners,
        )


def footprint_corners_in_target_frame(
    *,
    object_xy_m: tuple[float, float],
    object_yaw_rad: float,
    object_footprint_m: tuple[float, float],
    target_xy_m: tuple[float, float],
    target_yaw_rad: float,
) -> tuple[tuple[float, float], ...]:
    """Return object footprint corners in target coordinates."""

    _require_positive_pair(
        object_footprint_m,
        "object_footprint_m",
    )

    half_x = object_footprint_m[0] / 2.0
    half_y = object_footprint_m[1] / 2.0

    cos_object = math.cos(object_yaw_rad)
    sin_object = math.sin(object_yaw_rad)

    corners: list[tuple[float, float]] = []

    for local_x, local_y in (
        (-half_x, -half_y),
        (-half_x, half_y),
        (half_x, half_y),
        (half_x, -half_y),
    ):
        world_x = (
            object_xy_m[0]
            + cos_object * local_x
            - sin_object * local_y
        )

        world_y = (
            object_xy_m[1]
            + sin_object * local_x
            + cos_object * local_y
        )

        corners.append(
            point_in_target_frame(
                point_xy_m=(world_x, world_y),
                target_xy_m=target_xy_m,
                target_yaw_rad=target_yaw_rad,
            )
        )

    return tuple(corners)


def point_in_target_frame(
    *,
    point_xy_m: tuple[float, float],
    target_xy_m: tuple[float, float],
    target_yaw_rad: float,
) -> tuple[float, float]:
    """Express a world-frame point in target coordinates."""

    dx = point_xy_m[0] - target_xy_m[0]
    dy = point_xy_m[1] - target_xy_m[1]

    cos_target = math.cos(target_yaw_rad)
    sin_target = math.sin(target_yaw_rad)

    return (
        cos_target * dx + sin_target * dy,
        -sin_target * dx + cos_target * dy,
    )


def corners_inside_target(
    corners_target_frame_m: tuple[
        tuple[float, float],
        ...
    ],
    *,
    target_footprint_m: tuple[float, float],
    tolerance_m: float = 1e-9,
) -> bool:
    """Return True only when all four corners are inside."""

    _require_positive_pair(
        target_footprint_m,
        "target_footprint_m",
    )

    if tolerance_m < 0.0:
        raise PlacementEvaluationError(
            "tolerance_m must be >= 0"
        )

    half_x = target_footprint_m[0] / 2.0
    half_y = target_footprint_m[1] / 2.0

    return all(
        abs(x) <= half_x + tolerance_m
        and abs(y) <= half_y + tolerance_m
        for x, y in corners_target_frame_m
    )


def symmetry_aware_yaw_error_deg(
    object_yaw_rad: float,
    target_yaw_rad: float,
    *,
    symmetry_deg: float,
) -> float:
    """Return yaw error modulo object rotational symmetry."""

    if not 0.0 < symmetry_deg <= 360.0:
        raise PlacementEvaluationError(
            "symmetry_deg must be in (0, 360]"
        )

    period = math.radians(symmetry_deg)

    raw = (
        object_yaw_rad
        - target_yaw_rad
    )

    wrapped = (
        (raw + period / 2.0)
        % period
        - period / 2.0
    )

    return abs(math.degrees(wrapped))


def save_placement_metrics(
    path: str | Path,
    metrics: PlacementMetrics,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save placement metrics as JSON."""

    output_path = Path(path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload: dict[str, Any] = {
        "metrics": metrics.to_dict(),
    }

    if metadata is not None:
        payload["metadata"] = dict(metadata)

    output_path.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    return output_path


def _require_positive_pair(
    values: tuple[float, float],
    name: str,
) -> None:
    if (
        len(values) != 2
        or any(value <= 0.0 for value in values)
    ):
        raise PlacementEvaluationError(
            f"{name} must contain two positive values"
        )
