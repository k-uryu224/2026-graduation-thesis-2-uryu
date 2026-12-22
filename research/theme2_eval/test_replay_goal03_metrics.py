"""CPU-only unit tests for Goal03 state trace and replay safeguards."""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from replay_goal03_metrics import (
    _read_record, capture_state, describe, initial_state_difference,
    marker_ids, replay,
)


class Sim:
    def __init__(self):
        self.model = SimpleNamespace(
            site_names=["gripper0_grip_site", "akita_black_bowl_1_default_site"],
            geom_names=[f"wooden_cabinet_1_g{i}" for i in range(17, 21)],
            joint_names=["wooden_cabinet_1_top_level", "gripper0_finger_joint1", "gripper0_finger_joint2"],
            jnt_qposadr=np.asarray([0, 1, 2]),
        )
        self.data = SimpleNamespace(
            site_xpos=np.asarray([[0., 0., 1.], [0.2, 0., 0.9]], dtype=float),
            geom_xpos=np.asarray([[0., .1, 1.], [0., .2, 1.], [0.1, .1, 1.], [-0.1, .1, 1.]], dtype=float),
            qpos=np.asarray([0., .038, -.038]),
            qvel=np.zeros(3),
        )


class Env:
    def __init__(self, success):
        self._env = SimpleNamespace(sim=Sim())
        self.calls = 0
        self.success = success

    def reset(self, seed=None):
        self.calls = 0
        self._env.sim = Sim()
        return None, {}

    def step(self, action):
        self.calls += 1
        sim = self._env.sim
        sim.data.qpos[0] = -.15 if self.calls >= 2 else -.06
        sim.data.site_xpos[1, 2] += .05
        terminal = self.calls == 3
        if terminal:
            # Simulate LiberoEnv.step() auto-reset: resulting sim state is NEW episode.
            self._env.sim = Sim()
        return None, 0., np.asarray([terminal]), np.asarray([False]), {
            "is_success": np.asarray([terminal and self.success])
        }


def run_tests():
    ids = marker_ids(Sim().model)
    assert ids["drawer_qpos"] == 0 and ids["fingers"] == [1, 2]
    r = capture_state(Sim(), ids, 0, initial_drawer=0., initial_bowl_z=.9)
    assert r["step"] == 0 and abs(r["distance_gripper_bowl_site_m"] - np.sqrt(.05)) < 1e-9
    assert r["nearest_handle_geom"] == "wooden_cabinet_1_g17"
    print("MARKER_AND_DISTANCE_EXTRACTION_OK")

    initial = {"qpos": [0., .038, -.038], "qvel": [0., 0., 0.]}
    assert initial_state_difference(Sim(), initial)["qpos_max_abs_diff"] == 0.
    try:
        initial_state_difference(Sim(), {"qpos": [1., 0., 0.], "qvel": [0., 0., 0.]})
    except RuntimeError:
        pass
    else:
        raise AssertionError("Must refuse initial-state mismatch")
    print("INITIAL_STATE_GUARD_OK")

    env = Env(success=True)
    states, steps, report = replay(env, [np.zeros(7)] * 3, initial)
    assert report["replayed_success"] is True
    assert report["replayed_steps"] == 3
    assert report["terminal_state_not_sampled"]
    assert [r["step"] for r in states] == [0, 1, 2]
    assert states[-1]["drawer_qpos_m"] == -.15
    assert describe(states)["first_drawer_open_step"] == 2
    assert steps[-1]["is_success"]
    print("TERMINAL_AUTO_RESET_GUARD_OK")

    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "source.json"
        payload = {
            "success": False,
            "steps": 1,
            "metadata": {
                "model": "smolvla", "suite": "libero_goal", "task_id": 3,
                "condition": "base", "control_mode": "relative",
                "initial_state": initial,
            },
            "trajectory": [{"environment_action_7d": [0.] * 7, "is_success": False}],
        }
        file.write_text(json.dumps(payload), encoding="utf-8")
        rec, actions, state, mode = _read_record(file, "smolvla")
        assert len(actions) == 1 and mode == "relative"
        payload["trajectory"][0]["environment_action_7d"] = [0.] * 20
        file.write_text(json.dumps(payload), encoding="utf-8")
        try:
            _read_record(file, "smolvla")
        except ValueError:
            pass
        else:
            raise AssertionError("Must reject 20-D environment inputs")
        print("SOURCE_RECORD_VALIDATION_OK")

    print("STEP18_UNIT_TEST_OK")


if __name__ == "__main__":
    run_tests()
