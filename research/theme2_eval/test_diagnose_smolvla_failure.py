"""CPU-only tests for the SmolVLA visual diagnostic recorder."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from diagnose_smolvla_failure import (
    VisualDiagnosticRecorder,
    group_contact_sheets,
    validate_previous_baseline,
)


class FakeData:
    qpos = np.arange(48, dtype=np.float64)
    qvel = np.zeros(48, dtype=np.float64)


class FakeSim:
    data = FakeData()


class FakeRobot:
    sim = FakeSim()


class FakeEnv:
    def __init__(self):
        self._env = FakeRobot()
        self.init_state_id = 0
        self.count = 0

    def observation(self):
        return {"pixels": {
            "image": np.full((128, 128, 3), self.count * 30, dtype=np.uint8),
            "image2": np.full((128, 128, 3), 255 - self.count * 30, dtype=np.uint8),
        }}

    def reset(self, seed=None):
        self.count = 0
        self.init_state_id += 1
        return self.observation(), {}

    def step(self, action):
        self.count += 1
        return (self.observation(), 0.0, False, False,
                {"is_success": False})

    def close(self):
        pass


def main():
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        prior_path = folder / "prior.json"
        prior_path.write_text(json.dumps({
            "metadata": {
                "model": "smolvla", "suite": "libero_10",
                "task_id": 9, "condition": "base",
                "initial_state": {"qpos": [0.0] * 48, "qvel": [0.0] * 48},
            }, "steps": 280, "success": False,
        }), encoding="utf-8")
        prior = validate_previous_baseline(prior_path)
        assert prior["success"] is False
        print("PREVIOUS_RESULT_VALIDATION_OK")

        frames = folder / "frames"
        frames.mkdir()
        rec = VisualDiagnosticRecorder(FakeEnv(), frames, interval=2)
        rec.reset(seed=42)
        for _ in range(5):
            rec.step(np.zeros((7,), dtype=np.float32))
        assert rec.summary()["steps"] == 5
        assert rec.initial_state["init_state_id_after_explicit_reset"] == 1
        assert {row["step"] for row in rec.frames} == {0, 2, 4}
        assert len(rec.frames) == 6
        assert all((frames / row["filename"]).is_file() for row in rec.frames)
        for row in rec.frames:
            assert len(row["qpos"]) == 48
            assert len(row["qvel"]) == 48
        rec.close()
        print("SNAPSHOT_RECORDING_OK")

        sheets = group_contact_sheets(rec.frames, frames, folder)
        assert len(sheets) == 2
        for name in sheets:
            with Image.open(folder / name) as pic:
                assert pic.width > 0 and pic.height > 0
        print("CONTACT_SHEET_GENERATION_OK")

        try:
            group_contact_sheets(rec.frames, frames, folder)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Contact sheets must not be overwritten")
        print("OVERWRITE_PROTECTION_OK")
        print("STEP12_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
