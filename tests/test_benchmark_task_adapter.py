from types import SimpleNamespace

import numpy as np
import yaml

from so101_vla_response.benchmark.tasks import (
    PickObjectLiftAdapter,
)


def load_task():
    with open(
        "configs/task/pick_object.yaml",
        "r",
        encoding="utf-8",
    ) as f:
        return yaml.safe_load(f)["task"]


def make_data(
    z: float,
):
    site_xpos = np.zeros(
        (1, 3),
        dtype=np.float64,
    )

    site_xpos[0, 2] = z

    return SimpleNamespace(
        site_xpos=site_xpos
    )


def test_pick_object_success():
    adapter = PickObjectLiftAdapter(
        task=load_task(),
        object_site_id=0,
    )

    data = make_data(
        0.10
    )

    adapter.reset(
        data=data
    )

    assert (
        adapter.required_hold_frames
        == 15
    )

    data.site_xpos[0, 2] = 0.18

    for frame in range(15):
        state = adapter.update(
            data=data,
            frame_index=frame,
        )

    assert state["success"] is True

    outcome = adapter.finalize()

    assert outcome.success is True
    assert outcome.success_frame == 14
    assert outcome.failure_reason is None

    assert np.isclose(
        outcome.metrics["max_lift_m"],
        0.08,
    )


def test_pick_object_failure():
    adapter = PickObjectLiftAdapter(
        task=load_task(),
        object_site_id=0,
    )

    data = make_data(
        0.10
    )

    adapter.reset(
        data=data
    )

    data.site_xpos[0, 2] = 0.16

    for frame in range(30):
        adapter.update(
            data=data,
            frame_index=frame,
        )

    outcome = adapter.finalize()

    assert outcome.success is False
    assert outcome.success_frame is None

    assert (
        outcome.failure_reason
        == "minimum_lift_hold_not_reached"
    )


def test_hold_must_be_consecutive():
    adapter = PickObjectLiftAdapter(
        task=load_task(),
        object_site_id=0,
    )

    data = make_data(
        0.10
    )

    adapter.reset(
        data=data
    )

    data.site_xpos[0, 2] = 0.18

    for frame in range(10):
        adapter.update(
            data=data,
            frame_index=frame,
        )

    data.site_xpos[0, 2] = 0.10

    adapter.update(
        data=data,
        frame_index=10,
    )

    data.site_xpos[0, 2] = 0.18

    for frame in range(11, 21):
        adapter.update(
            data=data,
            frame_index=frame,
        )

    outcome = adapter.finalize()

    assert outcome.success is False
    assert outcome.metrics[
        "maximum_hold_frames"
    ] == 10
