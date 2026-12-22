"""CPU-only tests for EpisodeRecorder; no LIBERO model/environment required."""

import json
import tempfile
from pathlib import Path

import numpy as np

from episode_recorder import EpisodeRecorder


class MockEnv:
    def __init__(self, success):
        self.success = success
        self.step_count = 0
        self.received_shapes = []

    def reset(self, seed=None):
        self.step_count = 0
        return {"state": 0}, {}

    def step(self, action):
        self.received_shapes.append(np.asarray(action).shape)
        self.step_count += 1
        terminated = self.step_count == 2
        is_success = terminated and self.success
        return (
            {"state": self.step_count},
            0.0,
            np.array([terminated]),
            np.array([False]),
            {"is_success": np.array([is_success])},
        )

    def close(self):
        pass


def check_case(expected_success):
    inner = MockEnv(success=expected_success)
    recorder = EpisodeRecorder(inner)
    recorder.reset(seed=42)
    for _ in range(2):
        action = np.zeros((1, 7), dtype=np.float32)
        recorder.step(action)
    summary = recorder.summary({"model": "mock", "task_id": 0})
    assert summary["success"] is expected_success
    assert summary["success_observed"] is True
    assert summary["steps"] == 2
    assert summary["explicit_reset_calls"] == 1
    assert len(summary["trajectory"][0]["environment_action_7d"]) == 7
    assert inner.received_shapes == [(1, 7), (1, 7)]
    assert summary["metadata"]["task_id"] == 0
    return recorder


def main():
    recorder = check_case(True)
    print("SUCCESS_CASE_OK")
    check_case(False)
    print("FAILURE_CASE_OK")

    try:
        recorder.step(np.zeros(20))
    except ValueError:
        print("INVALID_ACTION_REJECTED_OK")
    else:
        raise AssertionError("20-D action should be rejected")

    with tempfile.TemporaryDirectory() as tmp:
        output_path = Path(tmp) / "episode.json"
        recorder.save_json(output_path)
        assert json.loads(output_path.read_text(encoding="utf-8"))["success"] is True
        try:
            recorder.save_json(output_path)
        except FileExistsError:
            print("OVERWRITE_PROTECTION_OK")
        else:
            raise AssertionError("Existing output must not be overwritten")

    recorder.reset(seed=43)
    assert recorder.summary()["steps"] == 0
    print("NEW_EPISODE_RESET_OK")
    print("COMMON_RECORD_TEST_OK")


if __name__ == "__main__":
    main()
