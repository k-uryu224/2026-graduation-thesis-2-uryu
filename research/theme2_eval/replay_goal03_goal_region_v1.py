"""Step 31: bowl position relative to the LIBERO goal region (top_region).

Replays saved 7-D actions for LIBERO-Goal task 3 and records, at every
step, the bowl world position, the wooden_cabinet_1_top_region site world
position/orientation, the bowl position in the site local frame, signed
margins to the region boundary, LIBERO check_contain(), the actual
success judgement, and the top-drawer qpos.

Terminal-state handling
-----------------------
LeRobot's LiberoEnv.step() applies the action through the wrapped LIBERO
env, evaluates check_success(), and then auto-resets the simulator when
terminated, before returning.  Sampling MuJoCo state after LiberoEnv.step()
would therefore read the *next* episode on a successful terminal step
(this is why the step-29 traces have terminal_state_not_sampled=true).

This program instead steps the wrapped env directly
(``env._env.step(action)``), exactly as LiberoEnv.step() does internally,
then evaluates ``env._env.check_success()`` and samples the state before
any reset.  No reset is issued after the terminal step, so the recorded
terminal row is the post-action / success-judgement state.

Region geometry
---------------
LIBERO SiteObject.in_box(this_position, this_mat, other_position) treats
the bowl as a point and uses a world-axis-aligned box:

    total_size = abs(this_mat @ self.size)
    ub = this_position + total_size
    lb = this_position - total_size
    lb[2] -= 0.01
    inside = all(other > lb) and all(other < ub)

Margins reported here are per world axis:
``min(bowl - lb, ub - bowl)``; positive inside, negative outside, zero on
the boundary (which in_box judges as outside because inequalities are
strict).  The bowl local coordinates ``this_mat.T @ (bowl - site_pos)``
are reported in addition, as requested.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from replay_goal03_metrics_conditions import (
    SUITE,
    TASK_ID,
    _name_id,
    _read_record,
    initial_state_difference,
    marker_ids,
)

BOWL_OBJECT = "akita_black_bowl_1"
BOWL_BODY = "akita_black_bowl_1_main"
SITE_OBJECT = "wooden_cabinet_1_top_region"
Z_LOWER_TOLERANCE_M = 0.01

COLUMNS = (
    "step",
    "bowl_x_m", "bowl_y_m", "bowl_z_m",
    "site_x_m", "site_y_m", "site_z_m",
    "site_mat_00", "site_mat_01", "site_mat_02",
    "site_mat_10", "site_mat_11", "site_mat_12",
    "site_mat_20", "site_mat_21", "site_mat_22",
    "bowl_local_x_m", "bowl_local_y_m", "bowl_local_z_m",
    "total_size_x_m", "total_size_y_m", "total_size_z_m",
    "margin_x_m", "margin_y_m", "margin_z_m",
    "check_contain", "is_success", "terminated", "drawer_qpos_m",
)


def region_geometry(site_pos, site_mat, site_size, bowl_pos):
    """Return local coords, total_size, bounds, margins and in_box result.

    Mirrors LIBERO SiteObject.in_box() exactly, including the 0.01 m
    loosening of the lower z bound and strict inequalities.
    """
    site_pos = np.asarray(site_pos, dtype=float).reshape(3)
    site_mat = np.asarray(site_mat, dtype=float).reshape(3, 3)
    site_size = np.asarray(site_size, dtype=float).reshape(3)
    bowl_pos = np.asarray(bowl_pos, dtype=float).reshape(3)

    local = site_mat.T @ (bowl_pos - site_pos)
    total_size = np.abs(site_mat @ site_size)
    ub = site_pos + total_size
    lb = site_pos - total_size
    lb = lb.copy()
    lb[2] -= Z_LOWER_TOLERANCE_M
    margins = np.minimum(bowl_pos - lb, ub - bowl_pos)
    inside = bool(np.all(bowl_pos > lb) and np.all(bowl_pos < ub))
    return {
        "local": local,
        "total_size": total_size,
        "lb": lb,
        "ub": ub,
        "margins": margins,
        "inside": inside,
    }


def validate_source(source: dict, model: str, condition: str, seed: int) -> None:
    meta = source.get("metadata", {})
    checks = {
        "model": (meta.get("model"), model),
        "condition": (meta.get("condition"), condition),
        "policy_seed": (meta.get("policy_seed"), seed),
        "environment_reset_seed": (meta.get("environment_reset_seed"), seed),
        "suite": (meta.get("suite"), SUITE),
        "task_id": (meta.get("task_id"), TASK_ID),
    }
    for key, (got, expected) in checks.items():
        if got != expected:
            raise ValueError(
                f"Source {key} mismatch: expected {expected!r}, got {got!r}"
            )


def ensure_output_clear(output_dir: Path) -> None:
    if output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {output_dir}"
        )


def _unwrap_libero_env(wrapped):
    """Return the innermost env exposing object_sites_dict, if any."""
    env = wrapped
    seen = set()
    while env is not None and id(env) not in seen:
        seen.add(id(env))
        if hasattr(env, "object_sites_dict"):
            return env
        env = getattr(env, "env", None)
    return None


def _body_id(model, name: str) -> int:
    import mujoco

    result = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name))
    if result < 0:
        raise ValueError(f"Unknown MuJoCo body: {name}")
    return result


def capture_region_state(sim, ids, site_size, step, check_contain, is_success,
                         terminated):
    data = sim.data
    bowl = np.asarray(data.body_xpos[ids["bowl_body"]], dtype=float).copy()
    site_pos = np.asarray(data.site_xpos[ids["site"]], dtype=float).copy()
    site_mat = np.asarray(data.site_xmat[ids["site"]], dtype=float).copy()
    site_mat = site_mat.reshape(3, 3)
    geo = region_geometry(site_pos, site_mat, site_size, bowl)
    row = {
        "step": int(step),
        "bowl_x_m": float(bowl[0]),
        "bowl_y_m": float(bowl[1]),
        "bowl_z_m": float(bowl[2]),
        "site_x_m": float(site_pos[0]),
        "site_y_m": float(site_pos[1]),
        "site_z_m": float(site_pos[2]),
        "bowl_local_x_m": float(geo["local"][0]),
        "bowl_local_y_m": float(geo["local"][1]),
        "bowl_local_z_m": float(geo["local"][2]),
        "total_size_x_m": float(geo["total_size"][0]),
        "total_size_y_m": float(geo["total_size"][1]),
        "total_size_z_m": float(geo["total_size"][2]),
        "margin_x_m": float(geo["margins"][0]),
        "margin_y_m": float(geo["margins"][1]),
        "margin_z_m": float(geo["margins"][2]),
        "check_contain": bool(check_contain),
        "is_success": bool(is_success),
        "terminated": bool(terminated),
        "drawer_qpos_m": float(data.qpos[ids["drawer_qpos"]]),
        "_in_box_computed": geo["inside"],
    }
    for i in range(3):
        for j in range(3):
            row[f"site_mat_{i}{j}"] = float(site_mat[i, j])
    return row


def replay_goal_region(env, actions, initial, seed):
    """Replay actions stepping the wrapped env; never auto-reset.

    Returns (rows, report).  Row step 0 is the post-reset initial state;
    row step n is the state after applying action n, sampled before any
    reset, including a successful terminal step.
    """
    env.reset(seed=seed)
    wrapped = env._env
    sim = wrapped.sim
    differences = initial_state_difference(sim, initial)

    inner = _unwrap_libero_env(wrapped)
    if inner is None:
        raise RuntimeError("Could not find LIBERO env with object_sites_dict")
    if SITE_OBJECT not in inner.object_sites_dict:
        raise RuntimeError(
            f"{SITE_OBJECT} not in object_sites_dict: "
            f"{sorted(inner.object_sites_dict)}"
        )
    site_object = inner.object_sites_dict[SITE_OBJECT]
    site_size = np.asarray(site_object.size, dtype=float).reshape(3).copy()

    ids = marker_ids(sim.model)
    ids["site"] = _name_id(sim.model, "site", SITE_OBJECT)
    if hasattr(inner, "obj_body_id") and BOWL_OBJECT in inner.obj_body_id:
        ids["bowl_body"] = int(inner.obj_body_id[BOWL_OBJECT])
    else:
        ids["bowl_body"] = _body_id(sim.model, BOWL_BODY)

    states_dict = getattr(inner, "object_states_dict", {}) or {}
    site_state = states_dict.get(SITE_OBJECT)
    bowl_state = states_dict.get(BOWL_OBJECT)

    def library_check_contain():
        if site_state is None or bowl_state is None:
            return None
        return bool(site_state.check_contain(bowl_state))

    rows = []
    contain_mismatches = []

    def record(step, is_success, terminated):
        lib = library_check_contain()
        row = capture_region_state(
            sim, ids, site_size, step,
            check_contain=False, is_success=is_success,
            terminated=terminated,
        )
        computed = row.pop("_in_box_computed")
        if lib is None:
            row["check_contain"] = bool(computed)
            row["check_contain_source"] = "computed_in_box"
        else:
            row["check_contain"] = bool(lib)
            row["check_contain_source"] = "libero_check_contain"
            if bool(lib) != bool(computed):
                contain_mismatches.append(
                    {"step": int(step), "libero": bool(lib),
                     "computed": bool(computed)}
                )
        rows.append(row)
        return row

    record(0, bool(wrapped.check_success()), False)

    succeeded = False
    terminal_step = None
    step_events = []
    for n, action in enumerate(actions, start=1):
        # Same call LiberoEnv.step() makes internally; it does not reset.
        _raw_obs, _reward, done, _info = wrapped.step(action)
        # Same success evaluation LiberoEnv.step() performs next, still
        # before its auto-reset.  We sample now and never reset.
        is_success = bool(wrapped.check_success())
        terminated = bool(done) or is_success
        succeeded = succeeded or is_success
        step_events.append(
            {"step": n, "is_success": is_success,
             "terminated": terminated, "done": bool(done)}
        )
        record(n, is_success, terminated)
        if terminated:
            terminal_step = n
            break

    report = {
        "initial_state_differences": differences,
        "replayed_steps": len(step_events),
        "replayed_success": bool(succeeded),
        "terminal_step": terminal_step,
        "terminal_state_sampled": terminal_step is not None,
        "site_object": SITE_OBJECT,
        "site_size_m": [float(v) for v in site_size],
        "bowl_object": BOWL_OBJECT,
        "check_contain_mismatches": contain_mismatches,
        "step_events_tail": step_events[-3:],
    }
    return rows, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--condition", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--source-result", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    if args.model != "pi05" or args.seed != 43:
        raise ValueError("Step 31 is restricted to pi05 seed 43")

    output_dir = Path(args.output_dir)
    ensure_output_clear(output_dir)

    source_path = Path(args.source_result)
    source, actions, initial, mode = _read_record(
        source_path, args.model, args.condition
    )
    validate_source(source, args.model, args.condition, args.seed)

    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    suite = benchmark.get_benchmark_dict()[SUITE](task_order_index=0)
    env = LiberoEnv(
        task_suite=suite,
        task_id=TASK_ID,
        task_suite_name=SUITE,
        obs_type="pixels_agent_pos",
        observation_width=256,
        observation_height=256,
        init_states=True,
        episode_index=0,
        control_mode=mode,
    )
    try:
        rows, report = replay_goal_region(env, actions, initial, args.seed)
    finally:
        env.close()

    report["model"] = args.model
    report["condition"] = args.condition
    report["seed"] = args.seed
    report["source_result"] = str(source_path)
    report["source_sha256"] = hashlib.sha256(
        source_path.read_bytes()
    ).hexdigest()
    report["original_steps"] = source["steps"]
    report["original_success"] = source["success"]
    report["steps_match"] = report["replayed_steps"] == source["steps"]
    report["success_match"] = report["replayed_success"] == source["success"]
    source_flags = [bool(r["is_success"]) for r in source["trajectory"]]
    replay_flags = [bool(r["is_success"]) for r in rows[1:]]
    report["success_flags_match"] = source_flags == replay_flags
    report["outcome_and_step_trace_match"] = all(
        (report["steps_match"], report["success_match"],
         report["success_flags_match"])
    )
    if not report["outcome_and_step_trace_match"]:
        raise RuntimeError(
            "Replay did not match source termination/success timeline: "
            + json.dumps(report, ensure_ascii=False)
            + "; no metric output was written"
        )
    if report["check_contain_mismatches"]:
        raise RuntimeError(
            "Computed in_box disagreed with LIBERO check_contain: "
            + json.dumps(report["check_contain_mismatches"])
        )

    first_inside = next(
        (r["step"] for r in rows if r["check_contain"]), None
    )
    final = rows[-1]
    report["first_check_contain_step"] = first_inside
    report["final_row"] = {k: final[k] for k in COLUMNS}
    report["recorded_rows"] = len(rows)

    output_dir.mkdir(parents=True)
    csv_path = output_dir / "goal_region_timeseries.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in COLUMNS})
    manifest_path = output_dir / "goal_region_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"STEP31_REPLAY_OK {args.condition} seed={args.seed}")


if __name__ == "__main__":
    main()
