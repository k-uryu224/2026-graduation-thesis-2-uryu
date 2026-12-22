"""CPU-only tests for the instruction-input probe; no models or LIBERO loaded."""

from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_recorder import EpisodeRecorder
from run_instruction_probe import compose_task_description, text_digest


BASE = "Pick up the black bowl and place it on the plate."


def rejects(callback):
    try:
        callback()
    except ValueError:
        return
    raise AssertionError("Expected ValueError")


def test_instruction_content():
    original = compose_task_description(BASE, "base")
    assert original == BASE
    assert text_digest(original) == text_digest(BASE)
    print("BASE_INSTRUCTION_UNCHANGED_OK")

    note = "The target is the black bowl."
    augmented = compose_task_description(BASE, "extra", note)
    assert augmented.startswith(BASE)
    assert augmented.endswith(note)
    assert augmented != BASE
    assert "Additional information:" in augmented
    assert text_digest(augmented) != text_digest(BASE)
    print("EXTRA_INSTRUCTION_COMPOSITION_OK")

    rejects(lambda: compose_task_description(BASE, "extra", " "))
    rejects(lambda: compose_task_description(BASE, "base", note))
    rejects(lambda: compose_task_description("", "base"))
    rejects(lambda: compose_task_description(BASE, "unknown"))
    print("INPUT_VALIDATION_OK")


class FakeEnv:
    def __init__(self):
        self.calls = 0

    def reset(self, seed=None):
        return {}, {}

    def step(self, action):
        self.calls += 1
        return {}, 0.0, np.array([True]), np.array([False]), {
            "is_success": np.array([True])
        }

    def close(self):
        pass


def test_metadata_recording():
    environment = EpisodeRecorder(FakeEnv())
    environment.reset(seed=42)
    environment.step(np.zeros((1, 7), dtype=np.float32))
    final_text = compose_task_description(BASE, "extra", "Synthetic test only")
    metadata = {
        "base_task_description": BASE,
        "additional_information": "Synthetic test only",
        "supplied_task_description": final_text,
        "supplied_task_sha256": text_digest(final_text),
    }
    with tempfile.TemporaryDirectory() as d:
        saved = Path(d) / "one.json"
        environment.save_json(saved, metadata)
        import json
        loaded = json.loads(saved.read_text(encoding="utf-8"))
        assert loaded["metadata"] == metadata
        assert loaded["steps"] == 1
        assert loaded["success"] is True
        assert len(loaded["trajectory"][0]["environment_action_7d"]) == 7
    environment.close()
    print("METADATA_AND_ACTION_RECORD_OK")


if __name__ == "__main__":
    test_instruction_content()
    test_metadata_recording()
    print("INSTRUCTION_PROBE_UNIT_TEST_OK")
