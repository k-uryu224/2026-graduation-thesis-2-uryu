from __future__ import annotations

from typing import Any, Mapping

from ..task_adapter import TaskAdapter
from .pick_object import PickObjectLiftAdapter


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

    raise ValueError(
        f"Unsupported benchmark task: {task_id}"
    )
