"""Unit tests for step 31 goal-region replay (no GPU / VLA needed)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from replay_goal03_goal_region_v1 import (
    ensure_output_clear,
    region_geometry,
    replay_goal_region,
    validate_source,
)

SIZE = np.array([0.02993, 0.07561, 0.10224])
CENTER = np.array([0.10, -0.20, 1.10])
IDENTITY = np.eye(3)


def libero_in_box(this_position, this_mat, other_position, size=SIZE):
    """Reference copy of LIBERO SiteObject.in_box() for cross-checking."""
    total_size = np.abs(this_mat @ size)
    ub = this_position + total_size
    lb = this_position - total_size
    lb = lb.copy()
    lb[2] -= 0.01
    return bool(np.all(other_position > lb) and np.all(other_position < ub))


def test_local_transform():
    # 90-degree rotation about z: local x axis points along world +y.
    mat = np.array([[0.0, -1.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0]])
    bowl = CENTER + np.array([0.0, 0.02, 0.03])
    geo = region_geometry(CENTER, mat, SIZE, bowl)
    assert np.allclose(geo["local"], [0.02, 0.0, 0.03]), geo["local"]
    # Identity: local equals world offset.
    geo = region_geometry(CENTER, IDENTITY, SIZE,
                          CENTER + np.array([0.01, -0.02, 0.03]))
    assert np.allclose(geo["local"], [0.01, -0.02, 0.03])
    print("STEP31_LOCAL_TRANSFORM_OK")


def test_in_box_agreement():
    mats = [
        IDENTITY,
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]),
    ]
    offsets = [
        np.array([0.0, 0.0, 0.0]),                    # centre: inside
        np.array([SIZE[0] - 1e-9, 0.0, 0.0]),         # just inside x
        np.array([SIZE[0], 0.0, 0.0]),                # x boundary: outside
        np.array([SIZE[0] + 0.01, 0.0, 0.0]),         # outside x
        np.array([0.0, -SIZE[1], 0.0]),               # y boundary: outside
        np.array([0.0, 0.0, SIZE[2]]),                # z top boundary
        np.array([0.0, 0.0, -SIZE[2] - 0.005]),       # within 0.01 z slack
        np.array([0.0, 0.0, -SIZE[2] - 0.01]),        # z slack boundary
        np.array([0.0, 0.0, -SIZE[2] - 0.02]),        # below z slack
        np.array([0.5, 0.5, 0.5]),                    # far outside
    ]
    for mat in mats:
        for offset in offsets:
            bowl = CENTER + offset
            geo = region_geometry(CENTER, mat, SIZE, bowl)
            expected = libero_in_box(CENTER, mat, bowl)
            assert geo["inside"] == expected, (mat, offset, geo, expected)
            # Margin sign must agree with inside/outside (0 == boundary).
            if expected:
                assert np.all(geo["margins"] > 0), geo["margins"]
            else:
                assert np.min(geo["margins"]) <= 0, geo["margins"]
    print("STEP31_IN_BOX_AGREEMENT_OK")


def test_margin_values():
    geo = region_geometry(CENTER, IDENTITY, SIZE, CENTER.copy())
    assert np.allclose(
        geo["margins"], [SIZE[0], SIZE[1], SIZE[2]]
    ), geo["margins"]
    # 2 cm beyond the +y face: margin_y == -0.02.
    bowl = CENTER + np.array([0.0, SIZE[1] + 0.02, 0.0])
    geo = region_geometry(CENTER, IDENTITY, SIZE, bowl)
    assert abs(geo["margins"][1] + 0.02) < 1e-12
    print("STEP31_MARGIN_VALUES_OK")


class _FakeSiteObject:
    size = SIZE


class _FakeInner:
    object_sites_dict = {"wooden_cabinet_1_top_region": _FakeSiteObject()}
    object_states_dict = {}
    obj_body_id = {"akita_black_bowl_1": 0}


class _FakeData:
    def __init__(self):
        self.body_xpos = np.zeros((1, 3))
        self.site_xpos = np.zeros((1, 3))
        self.site_xmat = np.tile(np.eye(3).reshape(9), (1, 1))
        self.qpos = np.zeros(64)


class _FakeSim:
    def __init__(self, data):
        self.data = data
        self.model = object()


class _FakeWrapped:
    """Mimics wrapped LIBERO env: step moves bowl; success at step 2."""

    def __init__(self, data):
        self.sim = _FakeSim(data)
        self.env = _FakeInner()
        self.data = data
        self.n = 0
        self.reset_calls = 0

    def step(self, action):
        self.n += 1
        if self.n == 1:
            self.data.body_xpos[0] = CENTER + np.array([0.5, 0.0, 0.0])
            return None, 0.0, False, {}
        self.data.body_xpos[0] = CENTER.copy()  # terminal: inside region
        return None, 1.0, True, {}

    def check_success(self):
        return self.n >= 2

    def reset(self):
        self.reset_calls += 1
        self.data.body_xpos[0] = np.zeros(3)  # initial state


class _FakeEnv:
    def __init__(self):
        self.data = _FakeData()
        self.data.site_xpos[0] = CENTER
        self._env = _FakeWrapped(self.data)

    def reset(self, seed=None):
        self.data.body_xpos[0] = np.array([9.0, 9.0, 9.0])


def test_terminal_state_not_reset(monkeypatch_ids):
    env = _FakeEnv()
    actions = [np.zeros(7), np.zeros(7), np.zeros(7)]
    initial = {"qpos": [0.0], "qvel": [0.0]}
    rows, report = replay_goal_region(env, actions, initial, seed=43)
    assert report["replayed_steps"] == 2
    assert report["replayed_success"] is True
    assert report["terminal_step"] == 2
    assert report["terminal_state_sampled"] is True
    # Terminal row must be the success state (bowl at region centre),
    # not the auto-reset initial state (zeros / 9,9,9).
    final = rows[-1]
    assert final["step"] == 2 and final["is_success"] is True
    assert np.allclose(
        [final["bowl_x_m"], final["bowl_y_m"], final["bowl_z_m"]], CENTER
    ), final
    assert final["check_contain"] is True
    assert env._env.reset_calls == 0
    print("STEP31_TERMINAL_STATE_OK")


def test_source_validation():
    source = {"metadata": {
        "model": "pi05", "condition": "extra", "policy_seed": 43,
        "environment_reset_seed": 43, "suite": "libero_goal", "task_id": 3,
    }}
    validate_source(source, "pi05", "extra", 43)
    for model, condition, seed in [
        ("smolvla", "extra", 43), ("pi05", "base", 43), ("pi05", "extra", 42),
    ]:
        try:
            validate_source(source, model, condition, seed)
        except ValueError:
            pass
        else:
            raise AssertionError((model, condition, seed))
    print("STEP31_SOURCE_VALIDATION_OK")


def test_no_overwrite():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "out"
        ensure_output_clear(out)
        out.mkdir()
        try:
            ensure_output_clear(out)
        except FileExistsError:
            pass
        else:
            raise AssertionError("existing output not refused")
    print("STEP31_NO_OVERWRITE_OK")


def main():
    test_local_transform()
    test_in_box_agreement()
    test_margin_values()
    test_source_validation()
    test_no_overwrite()

    # Patch MuJoCo-dependent helpers for the fake-env terminal test.
    import replay_goal03_goal_region_v1 as mod

    orig_marker_ids = mod.marker_ids
    orig_name_id = mod._name_id
    orig_diff = mod.initial_state_difference
    mod.marker_ids = lambda model: {"drawer_qpos": 0}
    mod._name_id = lambda model, kind, name: 0
    mod.initial_state_difference = lambda sim, initial: {
        "qpos_max_abs_diff": 0.0, "qvel_max_abs_diff": 0.0
    }
    try:
        test_terminal_state_not_reset(None)
    finally:
        mod.marker_ids = orig_marker_ids
        mod._name_id = orig_name_id
        mod.initial_state_difference = orig_diff

    print("STEP31_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
