"""Mock tests for the generic single-trial runner (step 34-4).

No VLA, LIBERO, torch, or numpy: fake adapter/policy/env reproduce the
call forms the recording bridge hooks. Execute-mode tests inject a fake
adapter factory and seeder, so no model or environment is ever loaded.
"""
import contextlib
import hashlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

from research.reasoning_transfer.runner.trial_runner import (
    TrialRunnerError,
    _default_adapter_factory,
    dry_run,
    main,
    run_trial,
    validate_manifest,
)
from research.reasoning_transfer.validation import ValidationError, validate_episode


def make_manifest(output_dir, **trial_overrides):
    trial = dict(
        schema_version="1.0", classification_version="1.0", run_id="runner-1",
        model="smolvla", checkpoint="fixture-model", checkpoint_revision=None,
        adapter_revision=None, environment_revision=None, suite="fixture-suite",
        task_id=0, condition_id="fixture-condition", pair_id="fixture-pair",
        policy_seed=7, environment_seed=42, max_steps=2,
        initial_state=dict(index=0),
        control_mode="relative", original_instruction="fixture",
        supplied_instruction="fixture supplied",
        supplied_instruction_sha256=hashlib.sha256(b"fixture supplied").hexdigest(),
        information=[dict(info_id="i1", claim="fixture-label", labels=["A"],
                          origin="external_reasoning", source_type="external_model",
                          source_ref="fixture-source", form="language",
                          truth="unknown", truth_evidence=None, confidence=None,
                          reflection_targets=[])],
        environment_metadata=None)
    trial.update(trial_overrides)
    return {"manifest_version": "1.0", "trial": trial, "output_dir": str(output_dir)}


class FakeSim:
    def __init__(self):
        self.data = type("Data", (), {"qpos": [0.0, 1.0], "qvel": [0.0]})()


class FakeInnerEnv:
    def __init__(self):
        self.sim = FakeSim()
        self.step_calls = 0

    def step(self, action):
        self.step_calls += 1
        self.sim.data.qpos = [float(self.step_calls), 1.0]
        return {"raw": self.step_calls}, 0.0, False, {}


class FakeEnv:
    """LiberoEnv-like: auto-reset on terminated, init_state_id exposed."""

    def __init__(self, terminate_at=2, init_state_id=0):
        self._env = FakeInnerEnv()
        self.sim = self._env.sim
        self.terminate_at = terminate_at
        self.init_state_id = init_state_id
        self.steps = 0
        self.reset_seeds = []

    def reset(self, seed=None):
        self.reset_seeds.append(seed)
        self.sim.data.qpos = [0.0, 1.0]
        self.sim.data.qvel = [0.0]
        self._env.step_calls = 0
        self.steps = 0
        return {"pixels": {}}, {"is_success": False}

    def step(self, action):
        self.steps += 1
        self._env.step(action)
        terminated = self.steps >= self.terminate_at
        info = {"is_success": bool(terminated)}
        if terminated:
            self.reset()
        return {"pixels": {}}, 1.0, terminated, False, info


class FakePolicy:
    def __init__(self):
        self.chunk_calls = 0

    def _get_action_chunk(self, batch):
        self.chunk_calls += 1
        return [[0.0] * 7]

    def select_action(self, batch):
        return self._get_action_chunk(batch)[0]


class FakeAdapter:
    def __init__(self, env=None, instruction="fixture", batch=None,
                 fail_after_steps=None, stop_after_steps=None):
        self.env = env if env is not None else FakeEnv()
        self.instruction = instruction
        self.batch = {} if batch is None else batch
        self.fail_after_steps = fail_after_steps
        self.stop_after_steps = stop_after_steps
        self.policy = FakePolicy()
        self.loaded_device = None
        self.run_calls = 0

    def load_model(self, device=None):
        self.loaded_device = device

    def create_env(self, task_id, suite=None, resolution=None, max_steps=None):
        return self.env, self.instruction, None

    def prepare_batch(self, observation, task_desc):
        return dict(self.batch)

    def run_episode(self, env, task_desc, max_steps=None, seed=None):
        self.run_calls += 1
        # Deliberately reset without a seed: the runner wrapper must
        # enforce the manifest environment_seed.
        observation, _ = env.reset()
        for step in range(1, max_steps + 1):
            batch = self.prepare_batch(observation, task_desc)
            action = self.policy.select_action(batch)
            observation, _reward, terminated, truncated, _info = env.step(action)
            if self.fail_after_steps is not None and step >= self.fail_after_steps:
                raise RuntimeError("fixture adapter failure")
            if self.stop_after_steps is not None and step >= self.stop_after_steps:
                return {"stopped": True}
            if terminated or truncated:
                break
        return {"done": True}


class TrialRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.output_dir = self.root / "out"
        self.factory_calls = []
        self.seed_calls = []

    def factory_for(self, adapter):
        def factory(model):
            self.factory_calls.append(model)
            return adapter
        return factory

    def seeder(self, seed):
        self.seed_calls.append(seed)

    def test_dry_run_has_no_side_effects(self):
        nested = self.root / "a" / "b"
        summary = dry_run(make_manifest(nested))
        self.assertEqual(summary["mode"], "dry-run")
        self.assertEqual(summary["run_id"], "runner-1")
        self.assertFalse(nested.exists())
        self.assertFalse((self.root / "a").exists())
        self.assertNotIn("experiments.model_adapters", sys.modules)
        self.assertNotIn("torch", sys.modules)

    def test_dry_run_rejects_existing_episode_without_touching_it(self):
        self.output_dir.mkdir()
        episode = self.output_dir / "runner-1.json"
        episode.write_text("keep me", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            dry_run(make_manifest(self.output_dir))
        self.assertEqual(episode.read_text(encoding="utf-8"), "keep me")

    def test_manifest_validation(self):
        good = make_manifest(self.output_dir)
        validate_manifest(good)

        with self.assertRaises(TrialRunnerError):
            validate_manifest([good, good])  # one trial only, no combinations
        bad = dict(good, unexpected=True)
        with self.assertRaises(TrialRunnerError):
            validate_manifest(bad)
        bad = make_manifest(self.output_dir)
        del bad["trial"]["checkpoint"]
        with self.assertRaises(TrialRunnerError):
            validate_manifest(bad)
        # Initial qpos/qvel must not be supplied in advance.
        bad = make_manifest(self.output_dir,
                            initial_state=dict(index=0, qpos=[0.0], qvel=[0.0]))
        with self.assertRaises(TrialRunnerError):
            validate_manifest(bad)
        bad = make_manifest(self.output_dir, supplied_instruction_sha256="0" * 64)
        with self.assertRaises(ValidationError):
            validate_manifest(bad)
        bad = make_manifest(self.output_dir)
        bad["execution"] = {"truncation_side": "middle"}
        with self.assertRaises(TrialRunnerError):
            validate_manifest(bad)
        bad = make_manifest("")
        with self.assertRaises(TrialRunnerError):
            validate_manifest(bad)
        self.assertFalse(self.output_dir.exists())

    def test_run_trial_records_one_episode_with_measured_initial_state(self):
        adapter = FakeAdapter()
        summary = run_trial(make_manifest(self.output_dir),
                            adapter_factory=self.factory_for(adapter),
                            seeder=self.seeder)
        self.assertEqual(self.factory_calls, ["smolvla"])  # exactly one trial
        self.assertEqual(adapter.loaded_device, "cuda:0")
        self.assertEqual(adapter.run_calls, 1)
        # Environment seed enforced on reset; policy seed applied before
        # the episode and again after each reset (the fake env also
        # auto-resets on termination, which passes through the wrapper).
        self.assertEqual(adapter.env.reset_seeds, [42, 42])
        self.assertEqual(self.seed_calls, [7, 7, 7])
        self.assertEqual(summary["seeded_reset_calls"], 2)
        self.assertEqual(summary["steps"], 2)
        self.assertEqual(summary["stop_reason"], "terminated")
        self.assertTrue(summary["environment_success"])
        self.assertEqual(summary["policy_call_count"], 2)
        # No tokens in the fake batch: unavailable, never estimated.
        self.assertEqual(summary["token_capture_statuses"],
                         ["unavailable", "unavailable"])
        self.assertEqual(summary["attention_mask_recorded_calls"], 0)

        episode_path = self.output_dir / "runner-1.json"
        saved = json.loads(episode_path.read_text(encoding="utf-8"))
        validate_episode(saved["trial"], saved["calls"], saved["steps"],
                         saved["outcome"])
        self.assertEqual(saved["trial"]["initial_state"],
                         {"index": 0, "qpos": [0.0, 1.0], "qvel": [0.0]})
        for call in saved["calls"]:
            self.assertIsNone(call["input_ids"])
            self.assertIsNone(call["attention_mask"])
            self.assertEqual(call["information_retention"],
                             [{"info_id": "i1", "status": "unknown",
                               "evidence": None}])
        self.assertEqual(
            summary["episode_sha256"],
            hashlib.sha256(episode_path.read_bytes()).hexdigest())
        # Seed wrapper removed; class-level reset resolution restored.
        self.assertNotIn("reset", vars(adapter.env))

    def test_actual_tokens_without_mask_stay_maskless(self):
        adapter = FakeAdapter(batch={"observation.language.tokens": [1, 2, 3]})
        summary = run_trial(make_manifest(self.output_dir),
                            adapter_factory=self.factory_for(adapter),
                            seeder=self.seeder)
        self.assertEqual(summary["token_capture_statuses"], ["actual", "actual"])
        self.assertEqual(summary["attention_mask_recorded_calls"], 0)
        saved = json.loads((self.output_dir / "runner-1.json").read_text(
            encoding="utf-8"))
        for call in saved["calls"]:
            self.assertEqual(call["input_ids"], [1, 2, 3])
            self.assertIsNone(call["attention_mask"])  # not estimated
            self.assertIsNone(call["token_limit"])  # not inferred

    def test_existing_episode_prevents_any_execution(self):
        self.output_dir.mkdir()
        (self.output_dir / "runner-1.json").write_text("{}", encoding="utf-8")
        adapter = FakeAdapter()
        with self.assertRaises(FileExistsError):
            run_trial(make_manifest(self.output_dir),
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertEqual(self.factory_calls, [])
        self.assertEqual(adapter.run_calls, 0)

    def test_adapter_error_propagates_and_writes_no_episode(self):
        adapter = FakeAdapter(fail_after_steps=1)
        with self.assertRaises(RuntimeError):
            run_trial(make_manifest(self.output_dir),
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertFalse((self.output_dir / "runner-1.json").exists())
        self.assertFalse(self.output_dir.exists())

    def test_incomplete_episode_is_not_saved_as_failure(self):
        adapter = FakeAdapter(stop_after_steps=1)
        with self.assertRaises(ValidationError):
            run_trial(make_manifest(self.output_dir),
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertFalse((self.output_dir / "runner-1.json").exists())
        self.assertFalse(self.output_dir.exists())

    def test_instruction_mismatch_stops_before_episode(self):
        adapter = FakeAdapter(instruction="different")
        with self.assertRaises(TrialRunnerError):
            run_trial(make_manifest(self.output_dir),
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertEqual(adapter.run_calls, 0)
        self.assertFalse(self.output_dir.exists())

    def test_initial_state_index_mismatch_stops_without_episode(self):
        adapter = FakeAdapter(env=FakeEnv(init_state_id=3))
        with self.assertRaises(TrialRunnerError):
            run_trial(make_manifest(self.output_dir),
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertFalse((self.output_dir / "runner-1.json").exists())
        self.assertFalse(self.output_dir.exists())

    def test_list_manifest_never_reaches_factory(self):
        adapter = FakeAdapter()
        manifest = make_manifest(self.output_dir)
        with self.assertRaises(TrialRunnerError):
            run_trial([manifest, manifest],
                      adapter_factory=self.factory_for(adapter),
                      seeder=self.seeder)
        self.assertEqual(self.factory_calls, [])

    def test_default_adapter_factory_is_lazy(self):
        factory = _default_adapter_factory("~/vla-instruction-transfer-deps/action-atlas")
        self.assertTrue(callable(factory))
        self.assertNotIn("experiments.model_adapters", sys.modules)

    def test_cli_dry_run_resolves_relative_output_without_creating_it(self):
        manifest = make_manifest("relative-out")
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            exit_code = main([str(manifest_path), "--dry-run"])
        self.assertEqual(exit_code, 0)
        result = json.loads(stdout.getvalue())
        self.assertEqual(result["mode"], "dry-run")
        self.assertEqual(result["episode_path"],
                         str(self.root / "relative-out" / "runner-1.json"))
        self.assertFalse((self.root / "relative-out").exists())


if __name__ == "__main__":
    unittest.main()
