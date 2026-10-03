from __future__ import annotations

import math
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


def legacy_result(
    *,
    z_trace: list[float],
    task: dict,
):
    fps = float(
        task["phases"]["timing"]["rate_hz"]
    )

    minimum_lift_m = float(
        task["success"]["minimum_lift_delta_m"]
    )

    hold_duration_s = float(
        task["success"]["hold_duration_s"]
    )

    hold_frames = int(
        math.ceil(
            hold_duration_s * fps
        )
    )

    initial_object_z = float(
        z_trace[0]
    )

    consecutive_hold = 0
    maximum_hold = 0
    success_frame = None

    final_lift_m = 0.0
    max_lift_m = -np.inf

    for frame_index, object_z in enumerate(
        z_trace[1:]
    ):
        lift_m = (
            float(object_z)
            - initial_object_z
        )

        final_lift_m = lift_m
        max_lift_m = max(
            max_lift_m,
            lift_m,
        )

        if lift_m >= minimum_lift_m:
            consecutive_hold += 1
        else:
            consecutive_hold = 0

        maximum_hold = max(
            maximum_hold,
            consecutive_hold,
        )

        if (
            success_frame is None
            and consecutive_hold
            >= hold_frames
        ):
            success_frame = frame_index

    success = (
        maximum_hold >= hold_frames
    )

    return {
        "success": success,
        "success_frame": success_frame,
        "final_lift_m": final_lift_m,
        "max_lift_m": max_lift_m,
        "maximum_hold_frames": maximum_hold,
        "required_hold_frames": hold_frames,
    }


def adapter_result(
    *,
    z_trace: list[float],
    task: dict,
):
    adapter = PickObjectLiftAdapter(
        task=task,
        object_site_id=0,
    )

    data = make_data(
        z_trace[0]
    )

    adapter.reset(
        data=data
    )

    for frame_index, object_z in enumerate(
        z_trace[1:]
    ):
        data.site_xpos[0, 2] = object_z

        adapter.update(
            data=data,
            frame_index=frame_index,
        )

    outcome = adapter.finalize()

    return {
        "success": outcome.success,
        "success_frame": outcome.success_frame,
        "final_lift_m":
            outcome.metrics["final_lift_m"],
        "max_lift_m":
            outcome.metrics["max_lift_m"],
        "maximum_hold_frames":
            outcome.metrics[
                "maximum_hold_frames"
            ],
        "required_hold_frames":
            outcome.metrics[
                "required_hold_frames"
            ],
    }


def assert_equivalent(
    z_trace: list[float],
):
    task = load_task()

    legacy = legacy_result(
        z_trace=z_trace,
        task=task,
    )

    adapter = adapter_result(
        z_trace=z_trace,
        task=task,
    )

    assert (
        adapter["success"]
        == legacy["success"]
    )

    assert (
        adapter["success_frame"]
        == legacy["success_frame"]
    )

    assert (
        adapter["maximum_hold_frames"]
        == legacy["maximum_hold_frames"]
    )

    assert (
        adapter["required_hold_frames"]
        == legacy["required_hold_frames"]
    )

    assert np.isclose(
        adapter["final_lift_m"],
        legacy["final_lift_m"],
    )

    assert np.isclose(
        adapter["max_lift_m"],
        legacy["max_lift_m"],
    )


def test_never_lifted():
    assert_equivalent(
        [0.065] * 211
    )


def test_successful_sustained_lift():
    trace = [0.065]

    trace += [0.065] * 100
    trace += [0.145] * 110

    assert_equivalent(trace)


def test_threshold_crossing_too_short():
    trace = [0.065]

    trace += [0.065] * 100
    trace += [0.145] * 10
    trace += [0.065] * 100

    assert_equivalent(trace)


def test_hold_interrupted_then_success():
    trace = [0.065]

    trace += [0.145] * 10
    trace += [0.065] * 5
    trace += [0.145] * 20
    trace += [0.065] * 175

    assert_equivalent(trace)


def test_exact_threshold():
    minimum_lift = 0.07

    trace = [0.065]

    trace += [
        0.065 + minimum_lift
    ] * 15

    trace += [0.065] * 195

    assert_equivalent(trace)


def test_realistic_rise_and_fall():
    initial = 0.065

    trace = [initial]

    trace += list(
        np.linspace(
            initial,
            initial + 0.085,
            80,
        )
    )

    trace += [
        initial + 0.085
    ] * 40

    trace += list(
        np.linspace(
            initial + 0.085,
            initial + 0.01,
            90,
        )
    )

    assert_equivalent(trace)
