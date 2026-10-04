from types import SimpleNamespace

import numpy as np
import yaml

from so101_vla_response.benchmark.tasks.factory import (
    build_task_adapter,
)
from so101_vla_response.benchmark.tasks.precision_place import (
    PrecisionPlaceTaskAdapter,
)

OBJECT_GEOM_ID = 10
GRIPPER_GEOM_ID = 20


def load_task():
    with open(
        "configs/task/precision_place.yaml",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)["task"]


def make_data(
    *,
    x: float = 0.280,
    y: float = 0.0,
    yaw_deg: float = 0.0,
    time_s: float = 0.0,
    contact: bool = False,
):
    site_xpos = np.zeros(
        (1, 3),
        dtype=np.float64,
    )

    site_xpos[0] = [
        x,
        y,
        0.065,
    ]

    yaw = np.deg2rad(yaw_deg)

    c = float(np.cos(yaw))
    s = float(np.sin(yaw))

    xmat = np.asarray(
        [
            [
                c,
                -s,
                0.0,
                s,
                c,
                0.0,
                0.0,
                0.0,
                1.0,
            ]
        ],
        dtype=np.float64,
    )

    contacts = []

    if contact:
        contacts.append(
            SimpleNamespace(
                geom1=OBJECT_GEOM_ID,
                geom2=GRIPPER_GEOM_ID,
            )
        )

    return SimpleNamespace(
        site_xpos=site_xpos,
        xmat=xmat,
        time=time_s,
        ncon=len(contacts),
        contact=contacts,
    )


def make_adapter():
    return PrecisionPlaceTaskAdapter(
        task=load_task(),
        object_site_id=0,
        object_body_id=0,
        object_geom_ids={
            OBJECT_GEOM_ID,
        },
        gripper_geom_ids={
            GRIPPER_GEOM_ID,
        },
    )


def test_precision_place_success():
    adapter = make_adapter()

    data = make_data(
        time_s=0.0
    )

    adapter.reset(
        data=data
    )

    state = adapter.update(
        data=data,
        frame_index=0,
    )

    assert state["contained"] is True
    assert state["released"] is True
    assert state["stable"] is False
    assert state["success"] is False

    data.time = 2.0

    state = adapter.update(
        data=data,
        frame_index=60,
    )

    assert state["stable"] is True
    assert state["success"] is True

    outcome = adapter.finalize()

    assert outcome.success is True
    assert outcome.success_frame == 60
    assert outcome.failure_reason is None
    assert outcome.metrics[
        "benchmark_version"
    ] == "v1"


def test_contact_prevents_release():
    adapter = make_adapter()

    data = make_data(
        time_s=0.0,
        contact=True,
    )

    adapter.reset(
        data=data
    )

    adapter.update(
        data=data,
        frame_index=0,
    )

    data.time = 3.0

    state = adapter.update(
        data=data,
        frame_index=90,
    )

    assert state["contained"] is True
    assert state["released"] is False
    assert state["success"] is False

    outcome = adapter.finalize()

    assert outcome.success is False
    assert (
        outcome.failure_reason
        == "object_not_released"
    )


def test_outside_target_fails():
    adapter = make_adapter()

    data = make_data(
        x=0.286,
        time_s=0.0,
    )

    adapter.reset(
        data=data
    )

    adapter.update(
        data=data,
        frame_index=0,
    )

    data.time = 3.0

    adapter.update(
        data=data,
        frame_index=90,
    )

    outcome = adapter.finalize()

    assert outcome.success is False
    assert (
        outcome.failure_reason
        == "object_not_contained"
    )


def test_yaw_and_translation_use_containment():
    adapter = make_adapter()

    data = make_data(
        x=0.282,
        yaw_deg=10.0,
        time_s=0.0,
    )

    adapter.reset(
        data=data
    )

    state = adapter.update(
        data=data,
        frame_index=0,
    )

    assert state["contained"] is False


def test_success_is_revoked_if_final_state_fails():
    adapter = make_adapter()

    data = make_data(
        time_s=0.0
    )

    adapter.reset(
        data=data
    )

    adapter.update(
        data=data,
        frame_index=0,
    )

    data.time = 2.0

    assert adapter.update(
        data=data,
        frame_index=60,
    )["success"] is True

    data.site_xpos[0, 0] = 0.286
    data.time = 2.1

    state = adapter.update(
        data=data,
        frame_index=63,
    )

    assert state["success"] is False

    outcome = adapter.finalize()

    assert outcome.success is False
    assert outcome.success_frame is None


def test_factory_builds_precision_place_adapter():
    adapter = build_task_adapter(
        task=load_task(),
        resources={
            "object_site_id": 0,
            "object_body_id": 0,
            "object_geom_ids": {
                OBJECT_GEOM_ID,
            },
            "gripper_geom_ids": {
                GRIPPER_GEOM_ID,
            },
        },
    )

    assert isinstance(
        adapter,
        PrecisionPlaceTaskAdapter,
    )


def test_factory_rejects_missing_resources():
    try:
        build_task_adapter(
            task=load_task(),
            resources={
                "object_site_id": 0,
            },
        )
    except ValueError as exc:
        assert (
            "precision_place_box_v0 requires"
            in str(exc)
        )
    else:
        raise AssertionError(
            "Missing resources were not rejected."
        )
