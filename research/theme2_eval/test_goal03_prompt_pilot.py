"""GPU-free tests for Goal03 CONTROL/EXTRA pilot setup."""
from pathlib import Path
import json
import tempfile

import numpy as np

from run_goal03_prompt_pilot import (
    load_conditions, compare_initial_states, prompt_for, baseline_record,
)


def run():
    conditions = load_conditions()
    base = "open the top drawer and put the bowl inside"
    assert set(conditions["conditions"]) == {"control", "extra"}
    control = prompt_for(base, conditions, "control")
    extra = prompt_for(base, conditions, "extra")
    assert control.startswith(base + "\n\nAdditional information:\n")
    assert extra.startswith(base + "\n\nAdditional information:\n")
    assert control != extra
    assert "starts closed" in extra
    assert "one gripper" in extra
    assert "starts closed" not in control
    assert "one gripper" not in control
    print("FROZEN_CONDITION_PROMPTS_OK")

    ref = {
        "qpos": [0.0, 0.5], "qvel": [0.1, -0.2],
        "init_state_id_after_explicit_reset": 1,
    }
    actual = {"qpos": [0.0, 0.5], "qvel": [0.1, -0.2], "init_state_id_after_explicit_reset": 1}
    assert compare_initial_states(ref, actual) == {
        "qpos_max_abs_diff": 0.0, "qvel_max_abs_diff": 0.0
    }
    changed = {**actual, "qpos": [0.0, 0.6]}
    try:
        compare_initial_states(ref, changed)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Initial-state mismatch was not rejected")
    print("BASE_INITIAL_STATE_GUARD_OK")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "base.json"
        payload = {
            "success": True, "steps": 20,
            "metadata": {
                "model": "smolvla", "suite": "libero_goal", "task_id": 3,
                "condition": "base", "task_description": base,
                "max_steps": 280, "initial_state": ref,
            },
        }
        p.write_text(json.dumps(payload), encoding="utf-8")
        assert baseline_record(p, "smolvla", base)["success"] is True
        try:
            baseline_record(p, "pi05", base)
        except ValueError:
            pass
        else:
            raise AssertionError("Wrong-model baseline was not rejected")
    print("BASE_SOURCE_VALIDATION_OK")
    print("STEP20_UNIT_TEST_OK")


if __name__ == "__main__":
    run()
