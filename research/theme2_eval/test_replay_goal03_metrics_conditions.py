"""CPU-only tests for non-BASE replay condition routing and output provenance."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

from replay_goal03_metrics_conditions import _read_record, run


def payload(condition: str, model: str = "xvla") -> dict:
    return {
        "success": True,
        "steps": 2,
        "metadata": {
            "suite": "libero_goal",
            "task_id": 3,
            "condition": condition,
            "model": model,
            "control_mode": "absolute" if model == "xvla" else "relative",
            "initial_state": {"qpos": [0.0, 0.038, -0.038], "qvel": [0.0, 0.0, 0.0]},
        },
        "trajectory": [
            {"environment_action_7d": [0.0] * 7, "is_success": False},
            {"environment_action_7d": [0.0] * 7, "is_success": True},
        ],
    }


class FakeSim:
    def __init__(self):
        self.model = SimpleNamespace(
            site_names=["gripper0_grip_site", "akita_black_bowl_1_default_site"],
            geom_names=[f"wooden_cabinet_1_g{i}" for i in range(17, 21)],
            joint_names=["wooden_cabinet_1_top_level", "gripper0_finger_joint1", "gripper0_finger_joint2"],
            jnt_qposadr=np.asarray([0, 1, 2]),
        )
        self.data = SimpleNamespace(
            qpos=np.asarray([0.0, 0.038, -0.038]),
            qvel=np.zeros(3),
            site_xpos=np.asarray([[0.0, 0.0, 1.0], [0.2, 0.0, 0.9]]),
            geom_xpos=np.asarray([[0.0, 0.1, 1.0], [0.0, 0.2, 1.0], [0.1, 0.1, 1.0], [-0.1, 0.1, 1.0]]),
        )


class FakeLiberoEnv:
    def __init__(self, **kwargs):
        assert kwargs["control_mode"] == "absolute"
        self._env = SimpleNamespace(sim=FakeSim())
        self.count = 0

    def reset(self, seed=42):
        self._env.sim = FakeSim()
        self.count = 0
        return {}, {}

    def step(self, action):
        self.count += 1
        terminal = self.count == 2
        if terminal:
            self._env.sim = FakeSim()  # Simulate auto-reset on terminal action.
        return {}, 0.0, terminal, False, {"is_success": terminal}

    def close(self):
        pass


def mock_libero_modules():
    library = ModuleType("libero")
    sub = ModuleType("libero.libero")
    sub.benchmark = SimpleNamespace(get_benchmark_dict=lambda: {"libero_goal": lambda **kwargs: object()})
    library.libero = sub
    lerobot = ModuleType("lerobot")
    envs = ModuleType("lerobot.envs")
    env_libero = ModuleType("lerobot.envs.libero")
    env_libero.LiberoEnv = FakeLiberoEnv
    lerobot.envs = envs
    envs.libero = env_libero
    return {
        "libero": library, "libero.libero": sub,
        "lerobot": lerobot, "lerobot.envs": envs, "lerobot.envs.libero": env_libero,
    }


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        p = root / "trial.json"
        for condition in ("base", "control", "extra"):
            p.write_text(json.dumps(payload(condition)), encoding="utf-8")
            source, actions, initial, mode = _read_record(p, "xvla", condition)
            assert mode == "absolute" and len(actions) == 2
            assert len(initial["qvel"]) == 3
            try:
                _read_record(p, "xvla", "base" if condition != "base" else "extra")
            except ValueError:
                pass
            else:
                raise AssertionError("Mismatched condition must be rejected")
        print("BASE_CONTROL_EXTRA_SOURCE_ACCEPTANCE_OK")

        p.write_text(json.dumps(payload("extra")), encoding="utf-8")
        wrong = payload("extra")
        wrong["trajectory"][1]["is_success"] = False
        p.write_text(json.dumps(wrong), encoding="utf-8")
        try:
            _read_record(p, "xvla", "extra")
        except ValueError:
            pass
        else:
            raise AssertionError("Inconsistent success flags must be rejected")
        wrong = payload("extra")
        wrong["trajectory"][0]["environment_action_7d"] = [0.0] * 20
        p.write_text(json.dumps(wrong), encoding="utf-8")
        try:
            _read_record(p, "xvla", "extra")
        except ValueError:
            pass
        else:
            raise AssertionError("20D environment input must be rejected")
        print("SOURCE_GUARDS_OK")

        p.write_text(json.dumps(payload("extra")), encoding="utf-8")
        to_add = mock_libero_modules()
        old = {name: sys.modules.get(name) for name in to_add}
        try:
            sys.modules.update(to_add)
            out = root / "xvla_extra"
            run(p, out, "xvla", 42, "extra")
            manifest = json.loads((out / "metrics_manifest.json").read_text(encoding="utf-8"))
            assert manifest["condition"] == "extra"
            assert manifest["replay"]["outcome_and_step_trace_match"] is True
            assert (out / "state_timeseries.csv").exists()
            assert manifest["replay"]["terminal_state_not_sampled"] is True
            try:
                run(p, out, "xvla", 42, "extra")
            except FileExistsError:
                pass
            else:
                raise AssertionError("Existing outputs must not be overwritten")
            print("EXTRA_MANIFEST_AND_REPLAY_GUARDS_OK")
        finally:
            for name, previous in old.items():
                if previous is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = previous

    print("STEP21_CONDITION_REPLAY_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
