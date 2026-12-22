"""Offline-only unit tests for the candidate baseline screen."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile

import numpy as np

from run_candidate_baseline import (
    InitialStateRecorder,
    catalog_description,
    validate_summary,
)


class FakeSimData:
    qpos = np.arange(48, dtype=np.float64)
    qvel = np.zeros(48, dtype=np.float64)


class FakeSim:
    data = FakeSimData()


class FakeInner:
    sim = FakeSim()


class FakeEnv:
    def __init__(self):
        self._env = FakeInner()
        self.init_state_id = 0
        self.n = 0

    def reset(self, seed=None):
        self.n = 0
        self.init_state_id += 1
        return {"obs": 1}, {}

    def step(self, action):
        self.n += 1
        success = self.n == 2
        return {"obs": self.n}, 0.0, success, False, {"is_success": success}

    def close(self):
        pass


def run_tests():
    with tempfile.TemporaryDirectory() as folder:
        catalog = Path(folder) / "catalog.json"
        catalog.write_text(json.dumps({
            "task_order_index": 0,
            "suites": [{"name": "libero_10", "tasks": [
                {"task_id": 9, "instruction": "put mug in microwave and close it"}
            ]}],
        }), encoding="utf-8")
        assert catalog_description(catalog, "libero_10", 9) == "put mug in microwave and close it"
        try:
            catalog_description(catalog, "libero_10", 8)
        except ValueError:
            pass
        else:
            raise AssertionError("Unknown task must be rejected")
    print("CATALOG_TASK_MATCHING_OK")

    recorder = InitialStateRecorder(FakeEnv())
    recorder.reset(seed=42)
    assert recorder.initial_state["init_state_id_after_explicit_reset"] == 1
    assert len(recorder.initial_state["qpos"]) == 48
    assert recorder.initial_state["qpos_sha256"]
    recorder.step(np.zeros((1, 7)))
    recorder.step(np.ones((1, 7)))
    summary = recorder.summary()
    validate_summary(summary, 280)
    assert summary["success"] is True
    assert summary["steps"] == 2
    recorder.close()
    print("INITIAL_STATE_AND_7D_ACTION_RECORD_OK")

    summary["trajectory"][0]["environment_action_7d"] = [0.0] * 20
    try:
        validate_summary(summary, 280)
    except RuntimeError:
        pass
    else:
        raise AssertionError("20D environment action must be rejected")
    print("INVALID_ACTION_DIM_REJECTED_OK")
    print("STEP11_UNIT_TEST_OK")


if __name__ == "__main__":
    run_tests()
