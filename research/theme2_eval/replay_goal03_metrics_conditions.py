"""Measure LIBERO-Goal Task 03 states from BASE, CONTROL, or EXTRA actions.

No VLA checkpoint is loaded. The source result is never changed. A completed
replay only confirms agreement in initial state, termination step and success;
full trajectory equivalence cannot be established from a source action log
without original per-step MuJoCo states.

On terminal success LeRobot's LiberoEnv.step() auto-resets the environment.
We therefore intentionally do NOT sample MuJoCo state after a terminal step.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODELS = ("smolvla", "pi05", "xvla")
CONDITIONS = ("base", "control", "extra")
SUITE = "libero_goal"
TASK_ID = 3
HANDLE_GEOMS = tuple(f"wooden_cabinet_1_g{i}" for i in range(17, 21))
BOWL_SITE = "akita_black_bowl_1_default_site"
GRIP_SITE = "gripper0_grip_site"
DRAWER_JOINT = "wooden_cabinet_1_top_level"
FINGER_JOINTS = ("gripper0_finger_joint1", "gripper0_finger_joint2")
DRAWER_OPEN_QPOS = -0.14  # WoodenCabinet task definition, verified in step 17

STATE_COLUMNS = (
    "step", "drawer_qpos_m", "drawer_displacement_from_initial_m",
    "drawer_is_open_libero", "bowl_x_m", "bowl_y_m", "bowl_z_m",
    "bowl_z_gain_m", "gripper_x_m", "gripper_y_m", "gripper_z_m",
    "distance_gripper_bowl_site_m", "distance_gripper_handle_geom_center_min_m",
    "nearest_handle_geom", "finger_joint1_qpos", "finger_joint2_qpos",
)


def _read_record(path: Path, model: str, condition: str):
    if condition not in CONDITIONS:
        raise ValueError(f"Unsupported replay condition: {condition}")
    with path.open(encoding="utf-8") as f:
        source = json.load(f)
    meta = source.get("metadata", {})
    if (meta.get("suite"), meta.get("task_id"), meta.get("condition")) != (SUITE, TASK_ID, condition):
        raise ValueError(f"Source must be {SUITE} task {TASK_ID} {condition.upper()}")
    if meta.get("model") != model:
        raise ValueError(f"Model mismatch: expected {model}, got {meta.get('model')}")
    expected_mode = "absolute" if model == "xvla" else "relative"
    if meta.get("control_mode") != expected_mode:
        raise ValueError(f"Unexpected source control mode: {meta.get('control_mode')}")
    if source.get("success") not in (True, False):
        raise ValueError("Source success must be a boolean")
    steps = source.get("steps")
    records = source.get("trajectory")
    if not isinstance(steps, int) or steps <= 0 or not isinstance(records, list) or len(records) != steps:
        raise ValueError("Source step count and trajectory disagree")
    if not all(isinstance(row, dict) and isinstance(row.get("is_success"), bool) for row in records):
        raise ValueError("Source trajectory requires boolean is_success for every step")
    if any(row["is_success"] for row in records) != source["success"]:
        raise ValueError("Source success and per-step flags are inconsistent")
    actions = []
    for i, row in enumerate(records):
        a = np.asarray(row.get("environment_action_7d"), dtype=float)
        if a.shape != (7,) or not np.all(np.isfinite(a)):
            raise ValueError(f"Invalid environment action at step {i + 1}")
        actions.append(a.astype(np.float32))
    initial = meta.get("initial_state", {})
    for k in ("qpos", "qvel"):
        if k not in initial:
            raise ValueError(f"Source missing initial {k}")
    return source, actions, initial, expected_mode


def _name_id(model, kind: str, name: str) -> int:
    method = getattr(model, f"{kind}_name2id", None)
    if callable(method):
        result = int(method(name))
        if result < 0:
            raise ValueError(f"Unknown {kind}: {name}")
        return result
    names = getattr(model, f"{kind}_names", None)
    if names is not None:
        normalized = [n.decode() if isinstance(n, bytes) else str(n) for n in names]
        if name in normalized:
            return normalized.index(name)
    try:
        import mujoco
        kind_enum = {"site": mujoco.mjtObj.mjOBJ_SITE,
                     "geom": mujoco.mjtObj.mjOBJ_GEOM,
                     "joint": mujoco.mjtObj.mjOBJ_JOINT}[kind]
        result = int(mujoco.mj_name2id(model, kind_enum, name))
        if result >= 0:
            return result
    except (ImportError, TypeError, AttributeError):
        pass
    raise ValueError(f"Unknown MuJoCo {kind}: {name}")


def marker_ids(model) -> dict:
    return {
        "grip": _name_id(model, "site", GRIP_SITE),
        "bowl": _name_id(model, "site", BOWL_SITE),
        "handles": [_name_id(model, "geom", n) for n in HANDLE_GEOMS],
        "drawer_qpos": int(model.jnt_qposadr[_name_id(model, "joint", DRAWER_JOINT)]),
        "fingers": [int(model.jnt_qposadr[_name_id(model, "joint", n)]) for n in FINGER_JOINTS],
    }


def capture_state(sim, ids: dict, step: int, initial_drawer: float, initial_bowl_z: float):
    data = sim.data
    bowl = np.asarray(data.site_xpos[ids["bowl"]], dtype=float).copy()
    grip = np.asarray(data.site_xpos[ids["grip"]], dtype=float).copy()
    handle_positions = np.asarray([data.geom_xpos[i] for i in ids["handles"]], dtype=float)
    distances = np.linalg.norm(handle_positions - grip[None, :], axis=1)
    closest_index = int(np.argmin(distances))
    dq = float(data.qpos[ids["drawer_qpos"]])
    row = {
        "step": int(step),
        "drawer_qpos_m": dq,
        "drawer_displacement_from_initial_m": dq - initial_drawer,
        "drawer_is_open_libero": bool(dq < DRAWER_OPEN_QPOS),
        "bowl_x_m": float(bowl[0]), "bowl_y_m": float(bowl[1]), "bowl_z_m": float(bowl[2]),
        "bowl_z_gain_m": float(bowl[2] - initial_bowl_z),
        "gripper_x_m": float(grip[0]), "gripper_y_m": float(grip[1]), "gripper_z_m": float(grip[2]),
        "distance_gripper_bowl_site_m": float(np.linalg.norm(grip - bowl)),
        "distance_gripper_handle_geom_center_min_m": float(distances[closest_index]),
        "nearest_handle_geom": HANDLE_GEOMS[closest_index],
        "finger_joint1_qpos": float(data.qpos[ids["fingers"][0]]),
        "finger_joint2_qpos": float(data.qpos[ids["fingers"][1]]),
    }
    if not all(np.isfinite(v) for v in row.values() if isinstance(v, (float, int))):
        raise ValueError(f"Non-finite MuJoCo state at step {step}")
    return row


def _boolean(value) -> bool:
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"Expected single environment flag, got {arr.shape}")
    return bool(arr.item())


def initial_state_difference(sim, initial: dict) -> dict:
    out = {}
    for key in ("qpos", "qvel"):
        expected = np.asarray(initial[key], dtype=float)
        actual = np.asarray(getattr(sim.data, key), dtype=float)
        if expected.shape != actual.shape or actual.size == 0:
            raise RuntimeError(f"Initial {key} shape mismatch: {expected.shape} vs {actual.shape}")
        diff = float(np.max(np.abs(expected - actual)))
        out[key + "_max_abs_diff"] = diff
        if diff > 1e-6:
            raise RuntimeError(f"Initial {key} mismatch: {diff}")
    return out


def replay(env, actions: list, initial: dict, seed: int = 42):
    env.reset(seed=seed)
    sim = env._env.sim
    differences = initial_state_difference(sim, initial)
    ids = marker_ids(sim.model)
    initial_drawer = float(sim.data.qpos[ids["drawer_qpos"]])
    initial_bowl_z = float(sim.data.site_xpos[ids["bowl"]][2])
    states = [capture_state(sim, ids, 0, initial_drawer, initial_bowl_z)]
    succeeded = False
    terminal_step = None
    step_events = []
    for n, action in enumerate(actions, start=1):
        _, _, terminated, truncated, info = env.step(action)
        success = _boolean(info["is_success"])
        term = _boolean(terminated)
        trunc = _boolean(truncated)
        succeeded = succeeded or success
        step_events.append({"step": n, "is_success": success, "terminated": term, "truncated": trunc})
        if term or trunc:
            terminal_step = n
            # WARNING: LiberoEnv.step() has already auto-reset the simulator.
            # Its current qpos/site/geom locations belong to the NEXT episode.
            break
        states.append(capture_state(sim, ids, n, initial_drawer, initial_bowl_z))
    replayed_steps = len(step_events)
    return states, step_events, {
        "initial_state_differences": differences,
        "replayed_steps": replayed_steps,
        "replayed_success": succeeded,
        "terminal_step": terminal_step,
        "terminal_state_not_sampled": terminal_step is not None,
        "sampled_states": len(states),
    }


def describe(states: list[dict]) -> dict:
    if not states:
        raise ValueError("No sampled states")
    def extreme(field, fn):
        row = fn(states, key=lambda item: item[field])
        return {"step": row["step"], "value": row[field]}
    opened = next((r["step"] for r in states if r["drawer_is_open_libero"]), None)
    return {
        "first_drawer_open_step": opened,
        "minimum_drawer_qpos_m": extreme("drawer_qpos_m", min),
        "maximum_bowl_z_gain_m": extreme("bowl_z_gain_m", max),
        "minimum_gripper_bowl_site_distance_m": extreme("distance_gripper_bowl_site_m", min),
        "minimum_gripper_handle_geom_center_distance_m": extreme("distance_gripper_handle_geom_center_min_m", min),
        "caution": "Distances to sites/geom centers are not contact distances. Bowl height change alone does not establish a stable grasp. No action-intent or instruction-following labels are inferred.",
    }


def _write_csv(path: Path, rows: list[dict]):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=STATE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def run(source_path: Path, output_dir: Path, model: str, seed: int, condition: str):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite output directory: {output_dir}")
    source, actions, initial, mode = _read_record(source_path, model, condition)
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    suite = benchmark.get_benchmark_dict()[SUITE](task_order_index=0)
    env = LiberoEnv(
        task_suite=suite, task_id=TASK_ID, task_suite_name=SUITE,
        obs_type="pixels_agent_pos", observation_width=256,
        observation_height=256, init_states=True, episode_index=0,
        control_mode=mode,
    )
    try:
        states, steps, report = replay(env, actions, initial, seed=seed)
    finally:
        env.close()
    report["original_steps"] = source["steps"]
    report["original_success"] = source["success"]
    report["steps_match"] = report["replayed_steps"] == source["steps"]
    report["success_match"] = report["replayed_success"] == source["success"]
    source_success_by_step = [bool(r["is_success"]) for r in source["trajectory"]]
    replay_success_by_step = [r["is_success"] for r in steps]
    report["success_flags_match"] = source_success_by_step == replay_success_by_step
    report["outcome_and_step_trace_match"] = all((
        report["steps_match"], report["success_match"], report["success_flags_match"]
    ))
    if not report["outcome_and_step_trace_match"]:
        raise RuntimeError(
            "Replay did not match source termination/success timeline: "
            + json.dumps(report, ensure_ascii=False)
            + "; no metric output was written"
        )

    output_dir.mkdir(parents=True)
    _write_csv(output_dir / "state_timeseries.csv", states)
    manifest = {
        "schema_version": 1,
        "purpose": "descriptive behavior trace for specified instruction condition; not a validated metric of reasoning",
        "source_result": str(source_path),
        "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "model": model,
        "suite": SUITE,
        "task_id": TASK_ID,
        "condition": condition,
        "control_mode": mode,
        "replay_seed": seed,
        "reset_index": 0,
        "replay": report,
        "descriptive_measures": describe(states),
        "states_csv": "state_timeseries.csv",
        "step_events": steps,
        "limitations": [
            "Original baseline has no per-step MuJoCo state; exact trajectory equality cannot be verified.",
            "The last success step auto-resets internally, so terminal post-action state is intentionally excluded.",
            "The selected handle geoms are strong positional candidates, not directly verified collision-grasp targets.",
            "Control modes remain model-specific (X-VLA absolute; others relative).",
            "Event thresholds for approach, grasp and manipulation intent have NOT been set.",
        ],
    }
    with (output_dir / "metrics_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("MODEL:", model)
    print("CONDITION:", condition)
    print("INITIAL_QPOS_MAX_DIFF:", report["initial_state_differences"]["qpos_max_abs_diff"])
    print("INITIAL_QVEL_MAX_DIFF:", report["initial_state_differences"]["qvel_max_abs_diff"])
    print("REPLAYED_STEPS:", report["replayed_steps"])
    print("REPLAYED_SUCCESS:", report["replayed_success"])
    print("OUTCOME_AND_STEP_TRACE_MATCH:", report["outcome_and_step_trace_match"])
    print("SAMPLED_STATES:", report["sampled_states"])
    print("MEASURES:", json.dumps(manifest["descriptive_measures"], ensure_ascii=False))
    print("OUTPUT_DIR:", output_dir)
    print("STEP21_CONDITION_STATE_TRACE_COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--source-result", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--validate-source-only", action="store_true", help="Validate the source record without simulation")
    args = parser.parse_args()
    if args.validate_source_only:
        src, actions, initial, mode = _read_record(args.source_result, args.model, args.condition)
        print("MODEL:", args.model)
        print("CONDITION:", args.condition)
        print("SOURCE_STEPS:", len(actions))
        print("SOURCE_SUCCESS:", src["success"])
        print("CONTROL_MODE:", mode)
        print("INITIAL_QPOS_LENGTH:", len(initial["qpos"]))
        print("INITIAL_QVEL_LENGTH:", len(initial["qvel"]))
        print("STEP21_SOURCE_VALIDATION_OK")
        return
    run(args.source_result, args.output_dir, args.model, args.seed, args.condition)


if __name__ == "__main__":
    main()
