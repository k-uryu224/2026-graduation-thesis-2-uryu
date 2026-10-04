from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..task_adapter import TaskAdapter
from .pick_object import PickObjectLiftAdapter
from .precision_place import PrecisionPlaceTaskAdapter


def build_task_adapter(
    *,
    task: dict[str, Any],
    resources: Mapping[str, Any],
) -> TaskAdapter:
    task_id = str(
        task["id"]
    )

    if task_id == "pick_object_top_grasp":
        if "object_site_id" not in resources:
            raise ValueError(
                "pick_object_top_grasp requires "
                "resource: object_site_id"
            )

        return PickObjectLiftAdapter(
            task=task,
            object_site_id=int(
                resources["object_site_id"]
            ),
        )

    if task_id == "precision_place_box_v0":
        required_resources = (
            "object_site_id",
            "object_body_id",
            "object_geom_ids",
            "gripper_geom_ids",
        )

        missing = [
            name
            for name in required_resources
            if name not in resources
        ]

        if missing:
            raise ValueError(
                "precision_place_box_v0 requires "
                "resources: "
                + ", ".join(missing)
            )

        return PrecisionPlaceTaskAdapter(
            task=task,
            object_site_id=int(
                resources["object_site_id"]
            ),
            object_body_id=int(
                resources["object_body_id"]
            ),
            object_geom_ids=set(
                resources["object_geom_ids"]
            ),
            gripper_geom_ids=set(
                resources["gripper_geom_ids"]
            ),
        )

    raise ValueError(
        f"Unsupported benchmark task: {task_id}"
    )
