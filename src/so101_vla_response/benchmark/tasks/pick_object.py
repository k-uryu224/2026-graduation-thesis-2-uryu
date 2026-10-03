from __future__ import annotations

import math
from typing import Any, Mapping

from ..task_adapter import (
    MetricValue,
    TaskAdapter,
    TaskOutcome,
)


class PickObjectLiftAdapter(TaskAdapter):
    """Success evaluator for the existing top-grasp task."""

    def __init__(
        self,
        *,
        task: dict[str, Any],
        object_site_id: int,
    ) -> None:
        timing = task["phases"]["timing"]
        success = task["success"]

        self.object_site_id = int(
            object_site_id
        )

        self.fps = float(
            timing["rate_hz"]
        )

        self.minimum_lift_m = float(
            success["minimum_lift_delta_m"]
        )

        self.hold_duration_s = float(
            success["hold_duration_s"]
        )

        self.required_hold_frames = int(
            math.ceil(
                self.hold_duration_s
                * self.fps
            )
        )

        if self.required_hold_frames <= 0:
            raise ValueError(
                "required_hold_frames must be positive"
            )

        self._reset_tracking()

    def _reset_tracking(
        self,
    ) -> None:
        self.initial_object_z: float | None = None
        self.final_lift_m = 0.0
        self.max_lift_m = float("-inf")

        self.consecutive_hold = 0
        self.maximum_hold = 0
        self.success_frame: int | None = None

    def reset(
        self,
        *,
        data: Any,
    ) -> None:
        self._reset_tracking()

        self.initial_object_z = float(
            data.site_xpos[
                self.object_site_id,
                2,
            ]
        )

    def update(
        self,
        *,
        data: Any,
        frame_index: int,
    ) -> Mapping[str, MetricValue]:
        if self.initial_object_z is None:
            raise RuntimeError(
                "reset() must be called before update()."
            )

        object_z = float(
            data.site_xpos[
                self.object_site_id,
                2,
            ]
        )

        lift_m = (
            object_z
            - self.initial_object_z
        )

        self.final_lift_m = lift_m
        self.max_lift_m = max(
            self.max_lift_m,
            lift_m,
        )

        if lift_m >= self.minimum_lift_m:
            self.consecutive_hold += 1
        else:
            self.consecutive_hold = 0

        self.maximum_hold = max(
            self.maximum_hold,
            self.consecutive_hold,
        )

        if (
            self.success_frame is None
            and self.consecutive_hold
            >= self.required_hold_frames
        ):
            self.success_frame = int(
                frame_index
            )

        return {
            "object_z_m": object_z,
            "lift_m": lift_m,
            "consecutive_hold_frames":
                self.consecutive_hold,
            "maximum_hold_frames":
                self.maximum_hold,
            "success":
                self.success_frame is not None,
        }

    def finalize(
        self,
    ) -> TaskOutcome:
        if self.initial_object_z is None:
            raise RuntimeError(
                "reset() must be called before finalize()."
            )

        success = (
            self.maximum_hold
            >= self.required_hold_frames
        )

        return TaskOutcome(
            success=success,
            success_frame=self.success_frame,
            failure_phase=None,
            failure_reason=(
                None
                if success
                else "minimum_lift_hold_not_reached"
            ),
            metrics={
                "initial_object_z_m":
                    self.initial_object_z,
                "final_lift_m":
                    self.final_lift_m,
                "max_lift_m":
                    self.max_lift_m,
                "minimum_lift_m":
                    self.minimum_lift_m,
                "required_hold_frames":
                    self.required_hold_frames,
                "maximum_hold_frames":
                    self.maximum_hold,
            },
        )
