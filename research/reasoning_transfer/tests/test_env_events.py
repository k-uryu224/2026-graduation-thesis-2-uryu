"""Mock tests for environment-step snapshots and event detection.

No VLA, LIBERO, torch or numpy: fake BDDL/inner/outer envs reproduce the
reset-settling and auto-reset behaviour that the recording bridge must
separate from real environment steps.
"""
import copy
import hashlib
import json
import unittest
from collections import deque
from pathlib import Path

from research.reasoning_transfer.adapters.action_atlas_recording import (
    RecordingBridge)
from research.reasoning_transfer.recording.env_events import (
    EventParams, capture_env_snapshot, detect_events,
    extract_snapshot_series, locate_bddl_env)
from research.reasoning_transfer.recording.episode_recorder import (
    EpisodeRecorder)
from research.reasoning_transfer.validation import validate_episode


def make_trial(max_steps=2, initial_qpos=(0.0, 1.0)):
    return dict(
        schema_version="1.0", classification_version="1.0", run_id="env-1",
        model="smolvla", checkpoint="fixture-model", checkpoint_revision=None,
        adapter_revision=None, environment_revision=None, suite="fixture-suite",
        task_id=0, condition_id="fixture-condition", pair_id="fixture-pair",
        policy_seed=42, environment_seed=42, max_steps=max_steps,
        initial_state=dict(index=0, qpos=list(initial_qpos), qvel=[0.0]),
        control_mode="relative", original_instruction="fixture",
        supplied_instruction="fixture",
        supplied_instruction_sha256=hashlib.sha256(b"fixture").hexdigest(),
        information=[dict(info_id="i1", claim="fixture-label", labels=["A"],
                          origin="external_reasoning",
                          source_type="external_model",
                          source_ref="fixture-source", form="language",
                          truth="unknown", truth_evidence=None, confidence=None,
                          reflection_targets=[])],
        environment_metadata=None)


class FakeState:
    def __init__(self, name, position, site=False):
        self.name = name
        self.position = list(position)
        self.site = site
        self.contacts = set()
        self.contain = set()
        self.ontop = set()
        self.gripper_contact = False

    def get_geom_state(self):
        if self.site:
            return {"site_xpos": list(self.position),
                    "site_xmat": [1, 0, 0, 0, 1, 0, 0, 0, 1]}
        return {"body_xpos": list(self.position),
                "body_xquat": [1, 0, 0, 0]}

    def check_contact(self, other):
        return other.name in self.contacts

    def check_contain(self, other):
        return other.name in self.contain

    def check_ontop(self, other):
        return other.name in self.ontop

    def get_joint_state(self):
        return [0.25]

    def is_open(self):
        return True

    def is_close(self):
        return False


class FakeGripper:
    pass


class FakeRobot:
    def __init__(self):
        self.gripper = FakeGripper()
        self.gripper_qpos = [0.04, 0.04]


class FakeBDDL:
    def __init__(self):
        self.bowl = FakeState("bowl", [0.0, 0.0, 0.0])
        self.cabinet = FakeState("cabinet", [0.3, 0.0, 0.0])
        self.region = FakeState("top_region", [0.3, 0.0, 0.1], site=True)
        self.objects_dict = {"bowl": object()}
        self.fixtures_dict = {"cabinet": object()}
        self.object_sites_dict = {"top_region": object()}
        self.object_states_dict = {"bowl": self.bowl,
                                   "cabinet": self.cabinet,
                                   "top_region": self.region}
        self.obj_of_interest = ["bowl"]
        self.robots = [FakeRobot()]
        self.robot0_eef_pos = [0.5, 0.0, 0.2]
        self.gripper_contact_calls = 0

    def get_object(self, name):
        return self.object_states_dict[name]

    def check_contact(self, a, b):
        if a is self.robots[0].gripper:
            self.gripper_contact_calls += 1
            return b.gripper_contact
        return a.check_contact(b)


class FakeSim:
    def __init__(self):
        self.data = type("Data", (), {"qpos": [0.0, 1.0], "qvel": [0.0]})()


class FakeInnerEnv:
    """Robosuite-like inner env; ``env`` is the BDDL task environment."""

    def __init__(self):
        self.sim = FakeSim()
        self.env = FakeBDDL()
        self.step_calls = 0
        self.settling = False

    def step(self, action):
        if self.settling:
            # Marker state that must never enter the event series.
            self.env.bowl.position = [9.0, 9.0, 9.0]
            return {"raw": "settling"}, 0.0, False, {}
        self.step_calls += 1
        self.sim.data.qpos = [float(self.step_calls), 1.0]
        bddl = self.env
        if self.step_calls == 1:
            bddl.robot0_eef_pos = [0.05, 0.0, 0.05]
            bddl.bowl.position = [0.0, 0.0, 0.05]
            bddl.bowl.gripper_contact = True
            bddl.robots[0].gripper_qpos = [0.001, 0.001]
        else:
            bddl.robot0_eef_pos = [0.3, 0.0, 0.2]
            bddl.bowl.position = [0.3, 0.0, 0.20]
            bddl.bowl.gripper_contact = True
            bddl.bowl.contain = {"top_region"}
        return {"raw": self.step_calls}, 1.0, False, {}


class FakeLiberoEnv:
    """Outer env: reset settling + internal auto-reset on terminated."""

    def __init__(self, terminate_at=2):
        self._env = FakeInnerEnv()
        self.sim = self._env.sim
        self.terminate_at = terminate_at
        self.steps = 0

    def reset(self, seed=None):
        self.sim.data.qpos = [0.0, 1.0]
        self.sim.data.qvel = [0.0]
        self._env.step_calls = 0
        self.steps = 0
        bddl = self._env.env
        bddl.bowl.position = [0.0, 0.0, 0.0]
        bddl.bowl.gripper_contact = False
        bddl.bowl.contain = set()
        bddl.robot0_eef_pos = [0.5, 0.0, 0.2]
        bddl.robots[0].gripper_qpos = [0.04, 0.04]
        # LiberoEnv.reset dummy-action settling steps.
        self._env.settling = True
        for _ in range(3):
            self._env.step([0.0] * 7)
        self._env.settling = False
        bddl.bowl.position = [0.0, 0.0, 0.0]
        return {"pixels": {}}, {"is_success": False}

    def step(self, action):
        self.steps += 1
        self._env.step(action)
        terminated = self.steps >= self.terminate_at
        info = {"is_success": bool(terminated)}
        if terminated:
            self.reset()  # auto-reset before returning
        return {"pixels": {}}, 1.0, terminated, False, info


class FakePolicy:
    def __init__(self):
        self._queues = {"action": deque()}

    def _get_action_chunk(self, batch):
        return [[0.0] * 7, [0.0] * 7]

    def select_action(self, batch):
        if not self._queues["action"]:
            self._queues["action"].extend(self._get_action_chunk(batch))
        return self._queues["action"].popleft()


class FakeAdapter:
    def __init__(self):
        self.policy = FakePolicy()

    def prepare_batch(self, observation, task_desc, env):
        return {}

    def run_episode(self, env, task_desc, max_steps=2, seed=42):
        observation, _ = env.reset(seed=seed)
        for _ in range(max_steps):
            batch = self.prepare_batch(observation, task_desc, env)
            action = self.policy.select_action(batch)
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        return {"steps": env.steps}


def make_params(**overrides):
    raw = dict(target_object_id="bowl", placement_target_id="top_region",
               approach_distance_m=0.10, approach_ambiguous_margin_m=0.02,
               gripper_closed_qpos_max=0.01, gripper_ambiguous_margin=0.005,
               grasp_window_steps=1, lift_height_m=0.10,
               lift_ambiguous_margin_m=0.02,
               contact_required_for_grasp=True)
    raw.update(overrides)
    return EventParams(**raw)


def synthetic_snapshot(eef, bowl, contact, gripper_qpos, placed=False):
    return {
        "schema_version": "env_snapshot/1", "phase": "step",
        "capture_status": "ok", "excluded_settling_steps": None,
        "objects_of_interest": ["bowl"],
        "entities": [{"id": "bowl", "kind": "object", "position": bowl,
                      "orientation_kind": None, "orientation": None,
                      "joint_state": None, "is_open": None, "is_close": None,
                      "status": "ok" if bowl else "unavailable", "errors": []}],
        "eef": {"position": eef, "source": "test",
                "status": "ok" if eef else "unavailable", "errors": []},
        "gripper": {"qpos": gripper_qpos, "source": "test",
                    "status": "ok" if gripper_qpos else "unavailable",
                    "errors": []},
        "contacts": [{"a": "gripper", "b": "bowl", "kind": "gripper_object",
                      "contact": contact,
                      "status": "ok" if contact is not None else "unavailable",
                      "error": None}],
        "relations": [{"a": "bowl", "b": "top_region", "contain": placed,
                       "ontop": False, "status": "ok", "error": None}],
    }


class CaptureTests(unittest.TestCase):
    def test_capture_ok_and_direct_gripper_contact(self):
        bddl = FakeBDDL()
        bddl.bowl.gripper_contact = True
        bddl.region.contain = {"bowl"}  # LIBERO: target.check_contain(obj)
        bddl.cabinet.ontop = {"bowl"}  # LIBERO: target.check_ontop(obj)
        snapshot = capture_env_snapshot(bddl, "initial",
                                        excluded_settling_steps=10)
        self.assertEqual(snapshot["capture_status"], "ok")
        self.assertEqual(snapshot["excluded_settling_steps"], 10)
        kinds = {(e["id"], e["kind"]) for e in snapshot["entities"]}
        self.assertEqual(kinds, {("bowl", "object"), ("cabinet", "fixture"),
                                 ("top_region", "site")})
        self.assertEqual(snapshot["eef"]["position"], [0.5, 0.0, 0.2])
        self.assertEqual(snapshot["gripper"]["qpos"], [0.04, 0.04])
        gripper_contacts = [c for c in snapshot["contacts"]
                            if c["kind"] == "gripper_object"]
        self.assertEqual(gripper_contacts[0]["contact"], True)
        self.assertGreaterEqual(bddl.gripper_contact_calls, 1)
        relations = {(r["a"], r["b"]): r for r in snapshot["relations"]}
        self.assertEqual(relations[("bowl", "top_region")]["contain"], True)
        self.assertEqual(relations[("bowl", "cabinet")]["ontop"], True)
        self.assertFalse(any(c["kind"] == "object_site"
                             for c in snapshot["contacts"]))
        json.dumps(snapshot)  # must stay JSON-serializable

    def test_capture_missing_values_are_unavailable_not_guessed(self):
        snapshot = capture_env_snapshot(None, "step")
        self.assertEqual(snapshot["capture_status"], "unavailable")
        self.assertIsNone(snapshot["eef"]["position"])
        bddl = FakeBDDL()
        del bddl.robot0_eef_pos
        bddl.robots = []
        snapshot = capture_env_snapshot(bddl, "step")
        self.assertEqual(snapshot["capture_status"], "partial")
        self.assertEqual(snapshot["eef"]["status"], "unavailable")
        self.assertEqual(snapshot["gripper"]["status"], "unavailable")
        self.assertTrue(all(c["contact"] is None for c in snapshot["contacts"]
                            if c["kind"] == "gripper_object"))

    def test_locate_bddl_env_three_forms(self):
        single = FakeLiberoEnv()
        self.assertIs(locate_bddl_env(single), single._env.env)
        vector = type("V", (), {"envs": [FakeLiberoEnv()]})()
        self.assertIs(locate_bddl_env(vector), vector.envs[0]._env.env)
        self.assertIs(locate_bddl_env(single._env), single._env.env)
        self.assertIsNone(locate_bddl_env(object()))


class BridgeSnapshotTests(unittest.TestCase):
    def run_bridge(self):
        adapter = FakeAdapter()
        env = FakeLiberoEnv(terminate_at=2)
        def factory(initial):
            return EpisodeRecorder(make_trial(initial_qpos=initial["qpos"]))
        bridge = RecordingBridge(adapter, recorder_factory=factory)
        bridge.run_episode(env, "fixture", max_steps=2, seed=42)
        return bridge, bridge.recorder.preview()

    def test_settling_excluded_and_terminal_pre_reset(self):
        bridge, bundle = self.run_bridge()
        validate_episode(bundle["trial"], bundle["calls"], bundle["steps"],
                         bundle["outcome"])
        series = extract_snapshot_series(bundle["steps"])
        self.assertEqual([e["state_index"] for e in series], [0, 1, 2])
        phases = [e["snapshot"]["phase"] for e in series]
        self.assertEqual(phases, ["initial", "step", "terminal_pre_reset"])
        self.assertEqual(series[0]["snapshot"]["excluded_settling_steps"], 3)
        self.assertEqual(bridge.settling_steps_excluded_total, 6)
        self.assertEqual(bridge.autoreset_count, 1)
        self.assertEqual(bridge.autoreset_settling_steps, 3)
        bowl_positions = []
        for entry in series:
            for entity in entry["snapshot"]["entities"]:
                if entity["id"] == "bowl":
                    bowl_positions.append(entity["position"])
        # Settling marker (9,9,9) excluded; terminal is pre-auto-reset.
        self.assertEqual(bowl_positions,
                         [[0.0, 0.0, 0.0], [0.0, 0.0, 0.05], [0.3, 0.0, 0.20]])
        self.assertEqual(bundle["steps"][-1]["state_after"]["qpos"], [2.0, 1.0])

    def test_old_records_without_snapshot_still_validate(self):
        _, bundle = self.run_bridge()
        old_steps = copy.deepcopy(bundle["steps"])
        for step in old_steps:
            step["state_before"].pop("env_snapshot", None)
            step["state_after"].pop("env_snapshot", None)
        validate_episode(bundle["trial"], bundle["calls"], old_steps,
                         bundle["outcome"])
        series = extract_snapshot_series(old_steps)
        result = detect_events(series, make_params())
        statuses = {e["event"]: e["status"] for e in result["events"]}
        self.assertEqual(statuses["approach"], "unevaluable")
        self.assertEqual(statuses["gripper_contact"], "unevaluable")

    def test_schema_snapshot_optional_and_consistent(self):
        path = (Path(__file__).resolve().parents[1]
                / "schemas" / "step.schema.json")
        schema = json.loads(path.read_text())
        before = schema["properties"]["state_before"]
        after = schema["properties"]["state_after"]
        self.assertNotIn("env_snapshot", before["required"])
        self.assertNotIn("env_snapshot", after["required"])
        self.assertEqual(before["properties"]["env_snapshot"],
                         after["properties"]["env_snapshot"])


class DetectorTests(unittest.TestCase):
    def test_detects_event_sequence(self):
        series = [
            {"state_index": 0, "snapshot": synthetic_snapshot(
                [0.5, 0, 0.2], [0, 0, 0], False, [0.04, 0.04])},
            {"state_index": 1, "snapshot": synthetic_snapshot(
                [0.05, 0, 0.05], [0, 0, 0.05], True, [0.001, 0.001])},
            {"state_index": 2, "snapshot": synthetic_snapshot(
                [0.3, 0, 0.2], [0.3, 0, 0.20], True, [0.001, 0.001],
                placed=True)},
            {"state_index": 3, "snapshot": synthetic_snapshot(
                [0.3, 0, 0.3], [0.3, 0, 0.20], False, [0.04, 0.04],
                placed=True)},
        ]
        result = detect_events(series, make_params())
        by_name = {e["event"]: e for e in result["events"]}
        self.assertEqual(by_name["approach"]["status"], "detected")
        self.assertEqual(by_name["approach"]["state_index"], 1)
        self.assertEqual(by_name["gripper_contact"]["status"], "detected")
        self.assertEqual(by_name["grasp_attempt"]["status"], "detected")
        self.assertEqual(by_name["lift"]["status"], "detected")
        self.assertEqual(by_name["release"]["status"], "detected")
        self.assertEqual(by_name["placement"]["status"], "detected")
        self.assertEqual(result["params_sha256"], make_params().sha256)

    def test_ambiguous_and_unevaluable(self):
        ambiguous = [
            {"state_index": 0, "snapshot": synthetic_snapshot(
                [0.11, 0, 0], [0, 0, 0], False, [0.04])},
            {"state_index": 1, "snapshot": synthetic_snapshot(
                [0.11, 0, 0], [0, 0, 0], None, None)},
        ]
        result = detect_events(ambiguous, make_params())
        by_name = {e["event"]: e for e in result["events"]}
        self.assertEqual(by_name["approach"]["status"], "ambiguous")
        self.assertEqual(by_name["gripper_contact"]["status"], "unevaluable")
        self.assertEqual(by_name["grasp_attempt"]["status"], "unevaluable")

    def test_params_must_be_fixed_in_full(self):
        params = make_params()
        self.assertEqual(EventParams.from_dict(params.to_dict()), params)
        with self.assertRaises(ValueError):
            EventParams.from_dict({"target_object_id": "bowl"})
        with self.assertRaises(ValueError):
            make_params(approach_distance_m=0)
        with self.assertRaises(ValueError):
            make_params(grasp_window_steps=-1)
        changed = make_params(approach_distance_m=0.2)
        self.assertNotEqual(params.sha256, changed.sha256)


if __name__ == "__main__":
    unittest.main()
