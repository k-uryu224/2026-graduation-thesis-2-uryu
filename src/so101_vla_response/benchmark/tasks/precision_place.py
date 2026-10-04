from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from ...evaluation.placement import (
    PlacementMetrics,
    PlacementObservation,
    PlacementSpec,
    PlacementSuccessEvaluator,
)
from ..task_adapter import (
    MetricValue,
    TaskAdapter,
    TaskOutcome,
)


class PrecisionPlaceTaskAdapter(TaskAdapter):
    """Frozen precision-placement benchmark evaluator."""

    def __init__(
        self,
        *,
        task: dict[str, Any],
        object_site_id: int,
        object_body_id: int,
        object_geom_ids: set[int],
        gripper_geom_ids: set[int],
    ) -> None:
        benchmark = task["benchmark"]

        if not bool(benchmark["frozen"]):
            raise ValueError(
                "Precision placement benchmark must be frozen."
            )

        self.benchmark_version = str(
            benchmark["version"]
        )

        target = task["target"]
        success = task["success"]

        self.object_site_id = int(object_site_id)
        self.object_body_id = int(object_body_id)

        self.object_geom_ids = {
            int(value)
            for value in object_geom_ids
        }

        self.gripper_geom_ids = {
            int(value)
            for value in gripper_geom_ids
        }

        if not self.object_geom_ids:
            raise ValueError(
                "object_geom_ids must not be empty"
            )

        if not self.gripper_geom_ids:
            raise ValueError(
                "gripper_geom_ids must not be empty"
            )

        target_center = target["center_m"]

        self.target_xy_m = (
            float(target_center[0]),
            float(target_center[1]),
        )

        self.target_yaw_rad = math.radians(
            float(target["yaw_deg"])
        )

        target_region = tuple(
            float(value)
            for value in target["region_size_m"]
        )

        target_footprint = tuple(
            float(value)
            for value in success[
                "target_footprint_m"
            ]
        )

        if target_region != target_footprint:
            raise ValueError(
                "target.region_size_m and "
                "success.target_footprint_m "
                "must match"
            )

        self.spec = PlacementSpec(
            object_footprint_m=tuple(
                float(value)
                for value in success[
                    "object_footprint_m"
                ]
            ),
            target_footprint_m=target_footprint,
            stability_duration_s=float(
                success[
                    "stability"
                ][
                    "duration_s"
                ]
            ),
            yaw_symmetry_deg=float(
                success[
                    "yaw_symmetry_deg"
                ]
            ),
            numerical_tolerance_m=float(
                success[
                    "containment"
                ][
                    "numerical_tolerance_m"
                ]
            ),
        )

        self.evaluator = PlacementSuccessEvaluator(
            self.spec
        )

        self._reset_tracking()

    def _reset_tracking(self) -> None:
        self.evaluator.reset()

        self.latest_metrics: (
            PlacementMetrics | None
        ) = None

        self.success_frame: int | None = None

    def reset(
        self,
        *,
        data: Any,
    ) -> None:
        del data
        self._reset_tracking()

    def _has_gripper_object_contact(
        self,
        data: Any,
    ) -> bool:
        for contact_index in range(
            int(data.ncon)
        ):
            contact = data.contact[
                contact_index
            ]

            geom1 = int(contact.geom1)
            geom2 = int(contact.geom2)

            if (
                geom1 in self.object_geom_ids
                and geom2
                in self.gripper_geom_ids
            ):
                return True

            if (
                geom2 in self.object_geom_ids
                and geom1
                in self.gripper_geom_ids
            ):
                return True

        return False

    def _object_yaw_rad(
        self,
        data: Any,
    ) -> float:
        matrix = data.xmat[
            self.object_body_id
        ]

        return math.atan2(
            float(matrix[3]),
            float(matrix[0]),
        )

    def update(
        self,
        *,
        data: Any,
        frame_index: int,
    ) -> Mapping[str, MetricValue]:
        object_position = data.site_xpos[
            self.object_site_id
        ]

        released = not (
            self._has_gripper_object_contact(
                data
            )
        )

        metrics = self.evaluator.update(
            PlacementObservation(
                time_s=float(data.time),
                object_xy_m=(
                    float(object_position[0]),
                    float(object_position[1]),
                ),
                object_yaw_rad=(
                    self._object_yaw_rad(
                        data
                    )
                ),
                target_xy_m=self.target_xy_m,
                target_yaw_rad=(
                    self.target_yaw_rad
                ),
                released=released,
            )
        )

        previous_success = (
            self.latest_metrics.success
            if self.latest_metrics
            is not None
            else False
        )

        self.latest_metrics = metrics

        if metrics.success:
            if not previous_success:
                self.success_frame = int(
                    frame_index
                )
        else:
            # Success must still hold at episode end.
            self.success_frame = None

        return {
            "success": metrics.success,
            "contained": metrics.contained,
            "released": metrics.released,
            "stable": metrics.stable,
            "stable_duration_s":
                metrics.stable_duration_s,
            "final_xy_error_mm":
                metrics.final_xy_error_mm,
            "final_yaw_error_deg":
                metrics.final_yaw_error_deg,
            "post_release_xy_excursion_mm":
                metrics.post_release_xy_excursion_mm,
        }

    def _failure_reason(
        self,
        metrics: PlacementMetrics,
    ) -> str | None:
        if metrics.success:
            return None

        if not metrics.contained:
            return "object_not_contained"

        if not metrics.released:
            return "object_not_released"

        if not metrics.stable:
            return "stability_duration_not_reached"

        return "placement_success_not_reached"

    def finalize(
        self,
    ) -> TaskOutcome:
        if self.latest_metrics is None:
            raise RuntimeError(
                "update() must be called before finalize()."
            )

        metrics = self.latest_metrics

        return TaskOutcome(
            success=metrics.success,
            success_frame=(
                self.success_frame
                if metrics.success
                else None
            ),
            failure_phase=None,
            failure_reason=self._failure_reason(
                metrics
            ),
            metrics={
                "benchmark_version":
                    self.benchmark_version,
                "contained":
                    metrics.contained,
                "released":
                    metrics.released,
                "stable":
                    metrics.stable,
                "stable_duration_s":
                    metrics.stable_duration_s,
                "final_x_error_mm":
                    metrics.final_x_error_mm,
                "final_y_error_mm":
                    metrics.final_y_error_mm,
                "final_xy_error_mm":
                    metrics.final_xy_error_mm,
                "final_yaw_error_deg":
                    metrics.final_yaw_error_deg,
                "post_release_xy_excursion_mm":
                    metrics.post_release_xy_excursion_mm,
            },
        )
