import yaml

from so101_vla_response.benchmark.tasks import (
    PickObjectLiftAdapter,
    build_task_adapter,
)


def load_task():
    with open(
        "configs/task/pick_object.yaml",
        "r",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)["task"]


def test_build_pick_adapter():
    adapter = build_task_adapter(
        task=load_task(),
        resources={
            "object_site_id": 3,
        },
    )

    assert isinstance(
        adapter,
        PickObjectLiftAdapter,
    )

    assert adapter.object_site_id == 3


def test_unknown_task_rejected():
    task = {
        "id": "unknown_task",
    }

    try:
        build_task_adapter(
            task=task,
            resources={},
        )
    except ValueError as exc:
        assert (
            "Unsupported benchmark task"
            in str(exc)
        )
    else:
        raise AssertionError(
            "Unknown task was not rejected."
        )
