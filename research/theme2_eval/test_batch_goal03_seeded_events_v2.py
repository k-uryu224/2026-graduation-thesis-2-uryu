"""CPU-only Step29 unit tests. No model/environment imports or GPU execution."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile

from batch_goal03_seeded_events_v2 import (
    MODELS, CONDITIONS, SEEDS, build_event_record, checksum,
    source_path, trial_name, trials, validate_sources, verify_clear_paths,
)


def fake_record(model: str, condition: str, seed: int) -> dict:
    prompt = "task plus " + condition
    sha = hashlib.sha256(prompt.encode()).hexdigest()
    state = {"qpos": [0.0, 0.038, -0.038], "qvel": [0.0, 0.0, 0.0]}
    return {
        "success": False, "success_observed": True, "steps": 2,
        "metadata": {
            "experiment_type": "goal03_seeded_short_prompt_v2",
            "model": model, "suite": "libero_goal", "task_id": 3,
            "condition": condition,
            "control_mode": "absolute" if model == "xvla" else "relative",
            "policy_seed": seed, "environment_reset_seed": seed, "replicate": 1,
            "max_steps": 280, "supplied_instruction_sha256": sha,
            "supplied_task_description": prompt,
            "audited_token_count": 20, "audited_token_limit": 50,
            "condition_config_sha256": "a" * 64,
            "token_audit_sha256": "b" * 64,
            "initial_state": state,
        },
        "trajectory": [
            {"environment_action_7d": [0] * 7, "is_success": False},
            {"environment_action_7d": [0] * 7, "is_success": False},
        ],
    }


def expect_fail(callback, error):
    try:
        callback()
    except error:
        return
    raise AssertionError(f"Expected {error.__name__}")


def check_matrix():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for model, condition, seed in trials():
            item = fake_record(model, condition, seed)
            source_path(root, model, condition, seed).write_text(json.dumps(item), encoding="utf-8")
        verified = validate_sources(root)
        assert len(verified) == 27
        assert len({trial_name(m, c, s) for m, c, s in trials()}) == 27
        print("STEP29_SOURCE_MATRIX_AND_SEED_GUARDS_OK")
        broken = root / "pi05_extra_seed43_rep1.json"
        item = json.loads(broken.read_text(encoding="utf-8"))
        item["metadata"]["policy_seed"] = 44
        broken.write_text(json.dumps(item), encoding="utf-8")
        expect_fail(lambda: validate_sources(root), ValueError)
        print("STEP29_INCORRECT_SEED_REJECTED")
        item["metadata"]["policy_seed"] = 43
        broken.write_text(json.dumps(item), encoding="utf-8")
        validate_sources(root)
        item["metadata"]["supplied_task_description"] = "modified"
        broken.write_text(json.dumps(item), encoding="utf-8")
        expect_fail(lambda: validate_sources(root), ValueError)
        print("STEP29_CHANGED_PROMPT_REJECTED")


def check_output_guards():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        traces = root / "traces"
        logs = root / "logs"
        verify_clear_paths(traces, logs)
        (traces / trial_name(MODELS[0], CONDITIONS[0], SEEDS[0])).mkdir(parents=True)
        expect_fail(lambda: verify_clear_paths(traces, logs), FileExistsError)
        print("STEP29_NO_OVERWRITE_GUARDS_OK")


def check_event_record():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        model, condition, seed = "pi05", "extra", 42
        src = source_path(root, model, condition, seed)
        data = fake_record(model, condition, seed)
        src.write_text(json.dumps(data), encoding="utf-8")
        trace = root / "trace"
        trace.mkdir()
        csv = trace / "state_timeseries.csv"
        csv.write_text(
            "step,drawer_qpos_m,drawer_is_open_libero,bowl_z_gain_m,"
            "distance_gripper_bowl_site_m,distance_gripper_handle_geom_center_min_m\n"
            "0,0,False,0,0.20,0.20\n"
            "1,-0.15,True,0.06,0.07,0.07\n"
            "2,-0.16,True,0.07,0.07,0.07\n",
            encoding="utf-8")
        manifest = {
            "model": model, "condition": condition, "suite": "libero_goal", "task_id": 3,
            "replay_seed": seed, "source_result": str(src), "source_sha256": checksum(src),
            "replay": {"outcome_and_step_trace_match": True, "replayed_success": False,
                       "replayed_steps": 2, "sampled_states": 3},
        }
        (trace / "metrics_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        row = build_event_record(model, condition, seed, data, src, trace)
        assert row["drawer_open_step"] == 1
        assert row["bowl_lift_5cm_step"] is None
        assert row["max_bowl_z_gain_m"] == 0.07
        manifest["source_sha256"] = "f" * 64
        (trace / "metrics_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        expect_fail(lambda: build_event_record(model, condition, seed, data, src, trace), ValueError)
        print("STEP29_REPLAY_MANIFEST_AND_EVENT_GUARDS_OK")


def main():
    check_matrix()
    check_output_guards()
    check_event_record()
    print("STEP29_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
