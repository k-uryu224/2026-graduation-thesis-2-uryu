"""Read-only inspection of measurable LIBERO-Goal task 03 scene state.

Identifies MuJoCo objects, joints and robot end-effector markers that might
support objective intermediate-action metrics. No policy inference, rollout,
model edits, package changes or action replay occurs in this script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


MATCH_TERMS = ("bowl", "cabinet", "drawer", "handle", "grip", "eef", "finger")


def _as_name(value):
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def model_names(model, kind):
    """Get MuJoCo names from compatible model APIs; missing names stay missing."""
    plural = {"body": "body_names", "geom": "geom_names", "site": "site_names", "joint": "joint_names"}[kind]
    names = getattr(model, plural, None)
    if names is not None:
        return [_as_name(name) for name in names]
    try:
        import mujoco
        obj = {
            "body": mujoco.mjtObj.mjOBJ_BODY,
            "geom": mujoco.mjtObj.mjOBJ_GEOM,
            "site": mujoco.mjtObj.mjOBJ_SITE,
            "joint": mujoco.mjtObj.mjOBJ_JOINT,
        }[kind]
        count_name = {"body": "nbody", "geom": "ngeom", "site": "nsite", "joint": "njnt"}[kind]
        count = int(getattr(model, count_name))
        return [mujoco.mj_id2name(model, obj, i) or "" for i in range(count)]
    except (ImportError, AttributeError, TypeError, ValueError):
        return []


def matching_entries(model, data, kind, terms=MATCH_TERMS):
    """Return names, IDs, and world positions or qpos values, if available."""
    names = model_names(model, kind)
    matches = []
    position_field = {"body": "body_xpos", "geom": "geom_xpos", "site": "site_xpos"}.get(kind)
    positions = getattr(data, position_field, None) if position_field else None
    addresses = getattr(model, "jnt_qposadr", None) if kind == "joint" else None
    nq = getattr(model, "nq", None)
    qpos = np.asarray(data.qpos) if kind == "joint" else None

    for idx, name in enumerate(names):
        if not name or not any(term.lower() in name.lower() for term in terms):
            continue
        row = {"id": idx, "name": name}
        if positions is not None:
            try:
                pos = np.asarray(positions[idx], dtype=float).reshape(-1)
                if pos.size == 3 and np.all(np.isfinite(pos)):
                    row["world_xyz"] = pos.tolist()
            except (IndexError, TypeError, ValueError):
                pass
        if addresses is not None and nq is not None:
            addr = int(addresses[idx])
            next_addr = int(addresses[idx + 1]) if idx + 1 < len(names) else int(nq)
            if 0 <= addr < next_addr <= qpos.size:
                row["qpos_address"] = addr
                row["qpos_values"] = qpos[addr:next_addr].astype(float).tolist()
        matches.append(row)
    return {"total_named": len(names), "matches": matches}


def state_max_diff(reference, actual, name):
    a = np.asarray(reference, dtype=float)
    b = np.asarray(actual, dtype=float)
    if a.shape != b.shape or a.size == 0:
        raise ValueError(f"{name} shape mismatch: {a.shape} != {b.shape}")
    return float(np.max(np.abs(a - b)))


def inspect_goal03(baseline_dir: Path, output_path: Path, seed: int):
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_path}")
    baseline = {}
    for name in ("smolvla", "pi05", "xvla"):
        path = baseline_dir / f"{name}_base.json"
        with path.open(encoding="utf-8") as stream:
            payload = json.load(stream)
        meta = payload.get("metadata", {})
        if (meta.get("suite"), meta.get("task_id"), meta.get("condition")) != ("libero_goal", 3, "base"):
            raise ValueError(f"Incorrect baseline metadata in {path}")
        baseline[name] = meta["initial_state"]

    # Import simulator only when running, not during unit tests.
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    suite = benchmark.get_benchmark_dict()["libero_goal"](task_order_index=0)
    env = None
    try:
        env = LiberoEnv(
            task_suite=suite,
            task_id=3,
            task_suite_name="libero_goal",
            obs_type="pixels_agent_pos",
            observation_width=256,
            observation_height=256,
            init_states=True,
            episode_index=0,
            control_mode="relative",
        )
        index_before = int(env.init_state_id)
        env.reset(seed=seed)
        index_after = int(env.init_state_id)
        sim = env._env.sim
        actual_qpos = np.asarray(sim.data.qpos).copy()
        actual_qvel = np.asarray(sim.data.qvel).copy()
        comparisons = {}
        for model_name, state in baseline.items():
            comparisons[model_name] = {
                "qpos_max_diff": state_max_diff(state["qpos"], actual_qpos, "qpos"),
                "qvel_max_diff": state_max_diff(state["qvel"], actual_qvel, "qvel"),
            }
        inventory = {
            kind: matching_entries(sim.model, sim.data, kind)
            for kind in ("body", "joint", "site", "geom")
        }
        report = {
            "schema_version": 1,
            "purpose": "initial-scene marker discovery, not a behavior evaluation",
            "suite": "libero_goal",
            "task_id": 3,
            "instruction": str(suite.get_task(3).language),
            "episode_index": 0,
            "seed": seed,
            "control_mode": "relative (inspection environment only)",
            "initial_state_index_before": index_before,
            "initial_state_index_after": index_after,
            "baseline_differences": comparisons,
            "qpos_dimension": int(actual_qpos.size),
            "qvel_dimension": int(actual_qvel.size),
            "name_matches": inventory,
            "cautions": [
                "Name matches are candidates only; verify semantics before metric design.",
                "Body center is not necessarily the grasp point or drawer handle.",
                "Initial scene alone cannot establish per-step motion or manipulation success.",
            ],
        }
    finally:
        if env is not None:
            env.close()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)

    for model_name, cmp in comparisons.items():
        print("BASELINE_STATE_DIFF:", model_name, cmp)
    for kind, item in inventory.items():
        rows = item["matches"]
        print(f"\n{kind.upper()}_MATCHES: {len(rows)} of {item['total_named']}")
        for row in rows[:80]:
            print(json.dumps(row, ensure_ascii=False))
        if len(rows) > 80:
            print("REMAINING_MATCHES_IN_JSON:", len(rows) - 80)
    print("STATE_AUDIT_REPORT:", output_path)
    print("STEP17_SCENE_STATE_AUDIT_COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    inspect_goal03(args.baseline_dir, args.output, args.seed)


if __name__ == "__main__":
    main()
