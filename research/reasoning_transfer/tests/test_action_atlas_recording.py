"""Mock tests for the Action Atlas recording bridge (step 34-3b).

No VLA, LIBERO, torch, or numpy: fake adapters/policies/envs reproduce the
three call forms found in the step 34-3a audit of model_adapters.py.
"""
import copy
import hashlib
import json
import unittest
from collections import deque

from research.reasoning_transfer.adapters.action_atlas_recording import (
    RecordingBridge, RecordingBridgeError, _Hook, _first_row_ints,
    _first_row_mask, _scalar_bool, _scalar_float)
from research.reasoning_transfer.recording.episode_recorder import EpisodeRecorder
from research.reasoning_transfer.validation import validate_episode


def make_trial(model="smolvla", max_steps=2, initial_qpos=(0.0, 1.0)):
    return dict(
        schema_version="1.0", classification_version="1.0", run_id="bridge-1",
        model=model, checkpoint="fixture-model", checkpoint_revision=None,
        adapter_revision=None, environment_revision=None, suite="fixture-suite",
        task_id=0, condition_id="fixture-condition", pair_id="fixture-pair",
        policy_seed=42, environment_seed=42, max_steps=max_steps,
        initial_state=dict(index=0, qpos=list(initial_qpos), qvel=[0.0]),
        control_mode="absolute" if model == "xvla" else "relative",
        original_instruction="fixture", supplied_instruction="fixture",
        supplied_instruction_sha256=hashlib.sha256(b"fixture").hexdigest(),
        information=[dict(info_id="i1", claim="fixture-label", labels=["A"],
                          origin="external_reasoning", source_type="external_model",
                          source_ref="fixture-source", form="language",
                          truth="unknown", truth_evidence=None, confidence=None,
                          reflection_targets=[])],
        environment_metadata=None)


class FakeSim:
    def __init__(self):
        self.data = type("Data", (), {"qpos": [0.0, 1.0], "qvel": [0.0]})()


class FakeInnerEnv:
    """Robosuite-like inner env: step advances sim state, 4-tuple return."""

    def __init__(self):
        self.sim = FakeSim()
        self.step_calls = 0

    def step(self, action):
        self.step_calls += 1
        self.sim.data.qpos = [float(self.step_calls), 1.0]
        return {"raw": self.step_calls}, 0.0, False, {}


class FakeLiberoEnv:
    """LiberoEnv-like outer env with internal auto-reset on terminated."""

    def __init__(self, terminate_at=2, with_inner=True, success=True):
        self._env = FakeInnerEnv() if with_inner else None
        self.sim = self._env.sim if with_inner else FakeSim()
        self.terminate_at = terminate_at
        self.success = success
        self.steps = 0
        self.reset_calls = 0

    def reset(self, seed=None):
        self.reset_calls += 1
        self.sim.data.qpos = [0.0, 1.0]
        self.sim.data.qvel = [0.0]
        if self._env is not None:
            self._env.step_calls = 0
        self.steps = 0
        return {"pixels": {}}, {"is_success": False}

    def step(self, action):
        self.steps += 1
        if self._env is not None:
            self._env.step(action)
        else:
            self.sim.data.qpos = [float(self.steps), 1.0]
        terminated = self.steps >= self.terminate_at
        info = {"is_success": bool(self.success and terminated)}
        if terminated:
            # LiberoEnv.step auto-resets before returning.
            self.reset()
        return {"pixels": {}}, 1.0, terminated, False, info


class FakeVectorEnv:
    """Vector-env wrapper: envs[0] is the LiberoEnv, batched returns."""

    def __init__(self, terminate_at=2):
        self.envs = [FakeLiberoEnv(terminate_at=terminate_at)]

    def reset(self, seed=None):
        obs, info = self.envs[0].reset(seed=seed)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.envs[0].step(action[0])
        return obs, [reward], [terminated], [truncated], {
            "is_success": [info["is_success"]]}


class FakePolicy:
    """Chunk-queue policy; chunk method name differs per model form."""

    def __init__(self, native_dim=7, chunk_size=2, chunk_method="_get_action_chunk"):
        self.native_dim = native_dim
        self.chunk_size = chunk_size
        self._queues = {"action": deque()}
        self._action_queue = deque()
        self.chunk_calls = 0
        self.select_calls = 0
        self.fail_on_select = None
        if chunk_method == "predict_action_chunk":
            self.predict_action_chunk = self._predict
        # _get_action_chunk is a real method below; pi05 form hides it.
        self._hide_get = chunk_method == "predict_action_chunk"

    def reset(self):
        self._queues["action"].clear()
        self._action_queue.clear()

    def _make_chunk(self):
        self.chunk_calls += 1
        base = float(self.chunk_calls * 10)
        return [[base + i] * self.native_dim for i in range(self.chunk_size)]

    def _get_action_chunk(self, batch):
        if self._hide_get:
            raise AssertionError("pi05 form must not call _get_action_chunk")
        return self._make_chunk()

    def _predict(self, batch):
        return self._make_chunk()

    def select_action(self, batch):
        self.select_calls += 1
        if self.fail_on_select == self.select_calls:
            raise RuntimeError("fixture select failure")
        queue = self._action_queue if self._hide_get else self._queues["action"]
        if not queue:
            if self._hide_get:
                chunk = self.predict_action_chunk(batch)
            else:
                chunk = self._get_action_chunk(batch)
            queue.extend(chunk)
        return [queue.popleft()]


class FakeAdapter:
    """Adapter with per-model prepare_batch arity and env-action shaping."""

    def __init__(self, form="smolvla", tokens=True, batch_values=None):
        self.form = form
        self.tokens = tokens
        self.batch_values = batch_values
        if form == "xvla":
            self.policy = FakePolicy(native_dim=20)
        elif form == "pi05":
            self.policy = FakePolicy(native_dim=7,
                                     chunk_method="predict_action_chunk")
        else:
            self.policy = FakePolicy(native_dim=7)

    def prepare_batch(self, observation, task_desc, env=None):
        if self.form == "smolvla" and env is not None:
            raise AssertionError("smolvla prepare_batch takes no env")
        batch = {"task": [task_desc]}
        if self.batch_values is not None:
            batch.update(self.batch_values)
        elif self.tokens:
            batch["observation.language.tokens"] = [[5, 6, 7]]
            batch["observation.language.attention_mask"] = [[1, 1, 0]]
        return batch

    def run_episode(self, env, task_desc, max_steps=2, **kwargs):
        self.policy.reset()
        if self.form == "smolvla":
            observation, _ = env.reset()
        else:
            observation, _ = env.reset(seed=kwargs.get("seed", 42))
        actions = []
        for _ in range(max_steps):
            if self.form == "smolvla":
                batch = self.prepare_batch(observation, task_desc)
            else:
                batch = self.prepare_batch(observation, task_desc, env)
            native = self.policy.select_action(batch)[0]
            if self.form == "xvla":
                env_action = [[float(i) for i in range(7)]]
            elif self.form == "pi05":
                env_action = [[0.5] * 7]
            else:
                env_action = [0.25] * 7
            actions.append(env_action)
            observation, reward, terminated, truncated, info = env.step(env_action)
            term = terminated[0] if isinstance(terminated, list) else terminated
            if term:
                break
        return {"success": True, "steps": len(actions), "actions": actions}


def run_bridge(form="smolvla", tokens=True, max_steps=2, terminate_at=2,
               batch_values=None):
    adapter = FakeAdapter(form=form, tokens=tokens,
                          batch_values=batch_values)
    env = FakeLiberoEnv(terminate_at=terminate_at) if form == "smolvla" \
        else FakeVectorEnv(terminate_at=terminate_at)
    recorder = EpisodeRecorder(make_trial(model=form, max_steps=max_steps))
    bridge = RecordingBridge(adapter, recorder, token_limit=48,
                             truncation_side="left")
    result = bridge.run_episode(env, "fixture", max_steps=max_steps)
    return adapter, env, recorder, bridge, result


class BridgeTests(unittest.TestCase):
    def test_scalar_false_and_zero_are_not_missing(self):
        import numpy as np

        # False / 0.0 are valid values, not missing data.
        self.assertIs(_scalar_bool(False), False)
        self.assertIs(_scalar_bool(np.bool_(False)), False)
        self.assertIs(_scalar_bool(np.array(False)), False)
        self.assertIs(_scalar_bool(np.array([False])), False)
        self.assertIs(_scalar_bool(True), True)
        self.assertIs(_scalar_bool(np.bool_(True)), True)
        self.assertEqual(_scalar_float(0.0), 0.0)
        self.assertEqual(_scalar_float(np.float64(0.0)), 0.0)
        self.assertEqual(_scalar_float(np.array(0.0)), 0.0)
        self.assertEqual(_scalar_float(np.array([0.0])), 0.0)
        # None is missing; multi-element and unconvertible values are rejected.
        self.assertIsNone(_scalar_bool(None))
        self.assertIsNone(_scalar_float(None))
        self.assertIsNone(_scalar_bool(np.array([True, False])))
        self.assertIsNone(_scalar_float(np.array([0.0, 1.0])))
        self.assertIsNone(_scalar_bool("false"))
        self.assertIsNone(_scalar_float("0.0"))

    def test_three_model_call_forms(self):
        for form, native_dim in (("smolvla", 7), ("pi05", 7), ("xvla", 20)):
            with self.subTest(form=form):
                adapter, env, recorder, bridge, result = run_bridge(form=form)
                bundle = recorder.finalize()
                self.assertEqual(result["steps"], 2)
                self.assertEqual(len(bundle["calls"]), 1)  # chunk of 2 reused
                self.assertEqual(len(bundle["steps"]), 2)
                for step in bundle["steps"]:
                    self.assertEqual(len(step["native_action"]), native_dim)
                    self.assertEqual(len(step["environment_action_7d"]), 7)
                call = bundle["calls"][0]
                self.assertEqual(call["capture_status"], "actual")
                self.assertEqual(call["input_ids"], [5, 6, 7])
                self.assertEqual(call["attention_mask"], [1, 1, 0])
                self.assertTrue(call["new_action_chunk"])
                # Capture is not a retention claim.
                self.assertEqual(call["original_instruction_retention"], "unknown")
                self.assertEqual(call["information_retention"][0]["status"],
                                 "unknown")

    def test_native_and_environment_actions_not_confused(self):
        _, _, recorder, _, _ = run_bridge(form="xvla")
        bundle = recorder.finalize()
        step = bundle["steps"][0]
        self.assertEqual(step["native_action"], [10.0] * 20)
        self.assertEqual(step["environment_action_7d"],
                         [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        # Second step reuses the chunk: native action advances within chunk.
        self.assertEqual(bundle["steps"][1]["native_action"], [11.0] * 20)
        self.assertEqual(bundle["steps"][0]["policy_call_id"],
                         bundle["steps"][1]["policy_call_id"])

    def test_unavailable_tokens_not_recorded_as_retained(self):
        _, _, recorder, _, _ = run_bridge(tokens=False)
        bundle = recorder.finalize()
        call = bundle["calls"][0]
        self.assertEqual(call["capture_status"], "unavailable")
        self.assertIsNone(call["input_ids"])
        self.assertIsNone(call["attention_mask"])
        self.assertEqual(call["information_retention"][0]["status"], "unknown")
        self.assertIsNone(call["information_retention"][0]["evidence"])

    def test_bool_attention_mask_recorded_as_zero_one(self):
        # LeRobot puts the mask in the batch as a bool tensor; NumPy and
        # Torch bool values must record as integer 0/1, not null.
        import numpy as np

        masks = [[[True, True, False]],
                 np.array([[True, True, False]])]
        # Torch is checked in a subprocess so importing it here cannot
        # pollute other tests that assert lazy model/torch loading.
        import subprocess
        import sys
        probe = subprocess.run(
            [sys.executable, "-c",
             "import torch\n"
             "from research.reasoning_transfer.adapters."
             "action_atlas_recording import _first_row_mask\n"
             "result = _first_row_mask(torch.tensor([[True, True, False]]))\n"
             "assert result == [1, 1, 0], result\n"
             "print('TORCH_BOOL_MASK_OK')"],
            capture_output=True, text=True)
        if probe.returncode == 0:
            self.assertIn("TORCH_BOOL_MASK_OK", probe.stdout)
        else:
            self.assertIn("No module named 'torch'", probe.stderr)
        for mask in masks:
            with self.subTest(mask_type=type(mask).__name__):
                _, _, recorder, _, _ = run_bridge(batch_values={
                    "observation.language.tokens": [[5, 6, 7]],
                    "observation.language.attention_mask": mask})
                bundle = recorder.finalize()
                call = bundle["calls"][0]
                self.assertEqual(call["capture_status"], "actual")
                self.assertEqual(call["input_ids"], [5, 6, 7])
                self.assertEqual(call["attention_mask"], [1, 1, 0])
                self.assertTrue(all(type(x) is int
                                    for x in call["attention_mask"]))
                # The recorded mask survives JSON and schema validation.
                loaded = json.loads(json.dumps(bundle))
                validate_episode(loaded["trial"], loaded["calls"],
                                 loaded["steps"], loaded["outcome"])
                self.assertEqual(loaded["calls"][0]["attention_mask"],
                                 [1, 1, 0])

    def test_mask_conversion_and_token_id_validation(self):
        import numpy as np

        # Bool/int masks convert; anything else is missing, not estimated.
        self.assertEqual(_first_row_mask([[True, False]]), [1, 0])
        self.assertEqual(_first_row_mask(np.array([[True, False]])), [1, 0])
        self.assertEqual(_first_row_mask([[1, 0]]), [1, 0])
        self.assertIsNone(_first_row_mask(None))
        self.assertIsNone(_first_row_mask([[1, 2]]))
        self.assertIsNone(_first_row_mask([[1, -1]]))
        self.assertIsNone(_first_row_mask([[1, 0.5]]))
        self.assertIsNone(_first_row_mask([["1", "0"]]))
        self.assertIsNone(_first_row_mask([[]]))
        # Token ID validation is not weakened by the mask fix: bool,
        # negative, non-integer, and string IDs are still rejected.
        self.assertEqual(_first_row_ints([[5, 6, 7]]), [5, 6, 7])
        self.assertIsNone(_first_row_ints([[True, False]]))
        self.assertIsNone(_first_row_ints([[5, -1]]))
        self.assertIsNone(_first_row_ints([[5, 1.5]]))
        self.assertIsNone(_first_row_ints([["5", "6"]]))
        _, _, recorder, _, _ = run_bridge(batch_values={
            "observation.language.tokens": [[True, False, True]],
            "observation.language.attention_mask": [[True, True, False]]})
        call = recorder.finalize()["calls"][0]
        self.assertEqual(call["capture_status"], "unavailable")
        self.assertIsNone(call["input_ids"])
        self.assertIsNone(call["attention_mask"])

    def test_none_mask_stays_null(self):
        _, _, recorder, _, _ = run_bridge(batch_values={
            "observation.language.tokens": [[5, 6, 7]],
            "observation.language.attention_mask": None})
        call = recorder.finalize()["calls"][0]
        self.assertEqual(call["capture_status"], "actual")
        self.assertEqual(call["input_ids"], [5, 6, 7])
        self.assertIsNone(call["attention_mask"])

    def test_mask_length_mismatch_rejected(self):
        with self.assertRaises(RecordingBridgeError):
            run_bridge(batch_values={
                "observation.language.tokens": [[5, 6, 7]],
                "observation.language.attention_mask": [[True, False]]})

    def test_terminal_state_is_pre_reset(self):
        # Outer env auto-resets on terminated; recorded state_after must be
        # the inner terminal state (qpos x=2), not the reset state (x=0).
        _, env, recorder, bridge, _ = run_bridge()
        bundle = recorder.finalize()
        self.assertEqual(bundle["steps"][-1]["state_after"]["qpos"], [2.0, 1.0])
        self.assertTrue(bundle["outcome"]["terminal_state_before_reset"])
        self.assertTrue(bundle["outcome"]["environment_success"])
        self.assertEqual(bridge.initial_state_snapshot["qpos"], [0.0, 1.0])

    def test_state_order_and_continuity(self):
        _, _, recorder, _, _ = run_bridge()
        bundle = recorder.finalize()
        self.assertEqual([s["state_before"]["state_index"] for s in bundle["steps"]],
                         [0, 1])
        self.assertEqual([s["state_after"]["state_index"] for s in bundle["steps"]],
                         [1, 2])
        self.assertEqual(bundle["steps"][0]["state_after"]["qpos"],
                         bundle["steps"][1]["state_before"]["qpos"])

    def test_hooks_restored_after_success(self):
        adapter, env, recorder, bridge, _ = run_bridge()
        self.assertNotIn("prepare_batch", vars(adapter))
        self.assertNotIn("select_action", vars(adapter.policy))
        self.assertNotIn("_get_action_chunk", vars(adapter.policy))
        self.assertNotIn("step", vars(env))
        self.assertNotIn("reset", vars(env))
        self.assertNotIn("step", vars(env._env))

    def test_exception_propagates_and_hooks_restored(self):
        adapter = FakeAdapter()
        adapter.policy.fail_on_select = 2
        env = FakeLiberoEnv()
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(adapter, recorder)
        with self.assertRaises(RuntimeError):
            bridge.run_episode(env, "fixture", max_steps=2)
        self.assertNotIn("prepare_batch", vars(adapter))
        self.assertNotIn("select_action", vars(adapter.policy))
        self.assertNotIn("step", vars(env))
        self.assertNotIn("step", vars(env._env))
        # First step was recorded; the failed call added no phantom step.
        self.assertEqual(recorder.step_count, 1)

    def test_terminated_without_inner_env_is_limitation_not_fabrication(self):
        adapter = FakeAdapter()
        env = FakeLiberoEnv(with_inner=False)
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(adapter, recorder)
        with self.assertRaises(RecordingBridgeError):
            bridge.run_episode(env, "fixture", max_steps=2)
        # Step 1 recorded; terminated step 2 was not recorded with a
        # post-reset state.
        self.assertEqual(recorder.step_count, 1)
        self.assertNotIn("step", vars(env))

    def test_recorder_factory_uses_measured_initial_state(self):
        adapter = FakeAdapter()
        env = FakeLiberoEnv()
        seen = {}

        def factory(initial_state):
            seen.update(copy.deepcopy(initial_state))
            return EpisodeRecorder(make_trial(
                initial_qpos=tuple(initial_state["qpos"])))

        bridge = RecordingBridge(adapter, recorder_factory=factory,
                                 information_ids=["i1"])
        bridge.run_episode(env, "fixture", max_steps=2)
        self.assertEqual(seen["qpos"], [0.0, 1.0])
        bundle = bridge.recorder.finalize()
        self.assertEqual(bundle["outcome"]["steps"], 2)

    def test_missing_success_info_is_unknown_not_false(self):
        adapter = FakeAdapter()
        env = FakeLiberoEnv()
        original_step = env.step

        def step_without_success(action):
            obs, reward, terminated, truncated, info = original_step(action)
            return obs, reward, terminated, truncated, {}

        env.step = step_without_success
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(adapter, recorder)
        bridge.run_episode(env, "fixture", max_steps=2)
        # environment_success unknown on last step: recorder outcome keeps
        # it null rather than inventing success/failure from terminated.
        bundle = recorder.preview()
        self.assertIsNone(bundle["steps"][-1]["environment_success"])
        self.assertIsNone(bundle["outcome"]["environment_success"])


class HookRestorationTests(unittest.TestCase):
    """Exact instance-attribute restoration (step 34-3c fix).

    A caller may install its own instance attribute before the bridge
    runs (the smoke driver installs a seeded ``env.reset`` wrapper).
    The bridge must put that exact value back, and must remove its
    temporary attribute when the original resolved through the class.
    """

    def test_class_attribute_reset_restored_to_class_resolution(self):
        env = FakeLiberoEnv()
        self.assertNotIn("reset", vars(env))
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(FakeAdapter(), recorder)
        bridge.run_episode(env, "fixture", max_steps=2)
        self.assertNotIn("reset", vars(env))
        self.assertNotIn("step", vars(env))
        # Class resolution still works after the temporary hooks.
        env.reset()

    def test_instance_attribute_reset_value_restored(self):
        env = FakeLiberoEnv()
        original_reset = env.reset

        def seeded_reset(seed=None):
            return original_reset(seed=42 if seed is None else seed)

        env.reset = seeded_reset
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(FakeAdapter(), recorder)
        bridge.run_episode(env, "fixture", max_steps=2)
        self.assertIn("reset", vars(env))
        self.assertIs(vars(env)["reset"], seeded_reset)
        self.assertNotIn("step", vars(env))

    def test_instance_attributes_restored_on_exception(self):
        adapter = FakeAdapter()
        adapter.policy.fail_on_select = 2
        env = FakeLiberoEnv()
        original_reset = env.reset

        def seeded_reset(seed=None):
            return original_reset(seed=42 if seed is None else seed)

        def own_step(action):
            return FakeLiberoEnv.step(env, action)

        env.reset = seeded_reset
        env.step = own_step
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(adapter, recorder)
        with self.assertRaises(RuntimeError):
            bridge.run_episode(env, "fixture", max_steps=2)
        self.assertIs(vars(env)["reset"], seeded_reset)
        self.assertIs(vars(env)["step"], own_step)
        self.assertNotIn("prepare_batch", vars(adapter))
        self.assertNotIn("select_action", vars(adapter.policy))
        self.assertNotIn("step", vars(env._env))

    def test_multiple_hooks_restore_independently(self):
        env = FakeLiberoEnv()
        original_step = env.step

        def own_step(action):
            return original_step(action)

        env.step = own_step  # instance attribute
        # reset stays a class attribute: the two must not interfere.
        recorder = EpisodeRecorder(make_trial())
        bridge = RecordingBridge(FakeAdapter(), recorder)
        bridge.run_episode(env, "fixture", max_steps=2)
        self.assertIs(vars(env)["step"], own_step)
        self.assertNotIn("reset", vars(env))

    def test_hook_captures_state_at_install_not_construction(self):
        env = FakeLiberoEnv()
        hook = _Hook(env, "reset", lambda seed=None: None)
        # Caller installs its own wrapper after hook construction but
        # before install; that later value is the one to restore.
        def seeded_reset(seed=None):
            return FakeLiberoEnv.reset(env, seed=seed)

        env.reset = seeded_reset
        hook.install()
        self.assertIsNot(vars(env)["reset"], seeded_reset)
        hook.restore()
        self.assertIs(vars(env)["reset"], seeded_reset)
        hook.restore()  # idempotent
        self.assertIs(vars(env)["reset"], seeded_reset)

    def test_hook_restore_without_install_is_noop(self):
        env = FakeLiberoEnv()
        hook = _Hook(env, "reset", lambda seed=None: None)
        hook.restore()
        self.assertNotIn("reset", vars(env))


if __name__ == "__main__":
    unittest.main()
