"""Synthetic unit tests for EpisodeRecorder; no real task, model or environment."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from research.reasoning_transfer.recording.episode_recorder import EpisodeRecorder
from research.reasoning_transfer.validation import ValidationError
from test_contracts import fixture


class EpisodeRecorderTests(unittest.TestCase):
    def make_recorder(self):
        trial, calls, steps, _ = fixture()
        return EpisodeRecorder(trial), trial, calls, steps

    def test_valid_capture_and_roundtrip(self):
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        for step in steps:
            rec.record_step(step)
        bundle = rec.finalize()
        self.assertEqual(bundle["outcome"]["environment_success"], True)
        self.assertEqual(bundle["outcome"]["steps"], 2)
        self.assertEqual(len(bundle["steps"][0]["environment_action_7d"]), 7)
        self.assertEqual(rec.saved_bundle(), bundle)

    def test_chunk_call_reused_across_steps(self):
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        rec.record_step(steps[0])
        rec.record_step(steps[1])
        self.assertEqual(len(rec.finalize()["calls"]), 1)

    def test_invalid_call_or_step_rejected(self):
        rec, _, calls, steps = self.make_recorder()
        bad_call = copy.deepcopy(calls[0])
        bad_call["run_id"] = "other"
        with self.assertRaises(ValidationError):
            rec.record_policy_call(bad_call)
        rec.record_policy_call(calls[0])
        bad_step = copy.deepcopy(steps[0])
        bad_step["step"] = 2
        with self.assertRaises(ValidationError):
            rec.record_step(bad_step)
        bad_step = copy.deepcopy(steps[0])
        bad_step["policy_call_id"] = "missing"
        with self.assertRaises(ValidationError):
            rec.record_step(bad_step)

    def test_duplicate_call_and_information_mismatch_rejected(self):
        rec, _, calls, _ = self.make_recorder()
        rec.record_policy_call(calls[0])
        with self.assertRaises(ValidationError):
            rec.record_policy_call(calls[0])
        rec, _, calls, _ = self.make_recorder()
        bad = copy.deepcopy(calls[0])
        bad["information_retention"] = []
        with self.assertRaises(ValidationError):
            rec.record_policy_call(bad)

    def test_no_steps_and_premature_end_rejected(self):
        rec, _, _, _ = self.make_recorder()
        with self.assertRaises(ValidationError):
            rec.finalize()
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        rec.record_step(steps[0])
        with self.assertRaises(ValidationError):
            rec.finalize()

    def test_saved_file_valid_and_no_overwrite(self):
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        for step in steps:
            rec.record_step(step)
        with tempfile.TemporaryDirectory() as tmp:
            rec.finalize(tmp)
            path = Path(tmp) / "fixture-1.json"
            original = path.read_bytes()
            data = json.loads(original)
            self.assertEqual(data["trial"]["run_id"], "fixture-1")
            rec2, _, calls2, steps2 = self.make_recorder()
            rec2.record_policy_call(calls2[0])
            for step in steps2:
                rec2.record_step(step)
            with self.assertRaises(FileExistsError):
                rec2.finalize(tmp)
            self.assertEqual(path.read_bytes(), original)
            self.assertFalse(list(Path(tmp).glob(".episode-*.tmp")))

    def test_finalize_freezes_and_returns_copy(self):
        rec, trial, calls, steps = self.make_recorder()
        trial["run_id"] = "mutated"
        rec.record_policy_call(calls[0])
        for step in steps:
            rec.record_step(step)
        result = rec.finalize()
        result["trial"]["run_id"] = "mutated"
        self.assertEqual(rec.saved_bundle()["trial"]["run_id"], "fixture-1")
        with self.assertRaises(ValidationError):
            rec.record_step(steps[0])
        with self.assertRaises(ValidationError):
            rec.finalize()

    def test_max_steps_termination_summary(self):
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        for step in steps:
            rec.record_step(step)
        bundle = rec.finalize()
        self.assertEqual(bundle["outcome"]["stop_reason"], "terminated")
        self.assertTrue(bundle["outcome"]["terminal_state_before_reset"])

    def test_max_steps_without_success(self):
        rec, _, calls, steps = self.make_recorder()
        rec.record_policy_call(calls[0])
        for step in steps:
            step["terminated"] = False
            step["environment_success"] = False
            rec.record_step(step)
        bundle = rec.finalize()
        self.assertEqual(bundle["outcome"]["stop_reason"], "max_steps")
        self.assertFalse(bundle["outcome"]["environment_success"])


if __name__ == "__main__":
    unittest.main()
