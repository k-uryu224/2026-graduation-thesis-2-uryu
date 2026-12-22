"""Step 29: replay the 27 saved Goal03 seeded-v2 action traces and summarize events.

Runs the existing condition-aware action replay in separate processes. No policy
inference/training, checkpoint load, source rewrite, or change to LIBERO/LeRobot.
Only per-step simulator state is newly measured. Fail closed on any mismatch.

Usage:
  python batch_goal03_seeded_events_v2.py --mode preflight
  python batch_goal03_seeded_events_v2.py --mode replay
  python batch_goal03_seeded_events_v2.py --mode summarize
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from replay_goal03_metrics_conditions import _read_record
from analyze_goal03_events import analyze_rows, read_trace

MODELS = ("pi05", "smolvla", "xvla")
CONDITIONS = ("base", "control", "extra")
SEEDS = (42, 43, 44)
SOURCE_ROOT = Path("results/theme2_eval/seeded_v2/libero_goal_task03")
TRACE_ROOT = Path("results/theme2_eval/state_traces/libero_goal_task03_seeded_v2")
SUMMARY_DIR = Path("results/theme2_eval/event_analysis/libero_goal_task03_seeded_v2")
LOG_ROOT = Path.home() / "theme2-step29-replay-logs"
REPLAYER = Path(__file__).with_name("replay_goal03_metrics_conditions.py")

FIELDS = (
    "model", "condition", "seed", "source_success", "source_steps",
    "handle_near_8cm_step", "drawer_open_step", "bowl_near_8cm_step",
    "bowl_lift_5cm_step", "max_bowl_z_gain_m", "last_sampled_bowl_z_gain_m",
    "min_drawer_qpos_m", "min_handle_distance_m", "min_bowl_distance_m",
    "handle_before_bowl", "drawer_before_lift",
    "sampled_states", "source_sha256", "trace_sha256", "manifest_sha256",
)


def trials():
    return ((model, condition, seed) for model in MODELS
            for condition in CONDITIONS for seed in SEEDS)


def source_path(root: Path, model: str, condition: str, seed: int) -> Path:
    return root / f"{model}_{condition}_seed{seed}_rep1.json"


def trial_name(model: str, condition: str, seed: int) -> str:
    return f"{model}_{condition}_seed{seed}_rep1"


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_sources(root: Path = SOURCE_ROOT) -> dict:
    """No simulator or GPU access. Strict input and provenance validation."""
    first_qpos, first_qvel = None, None
    shared_config_hash = None
    shared_audit_hash = None
    sha_by_condition = {}
    verified = {}
    for model, condition, seed in trials():
        path = source_path(root, model, condition, seed)
        source, actions, initial, _ = _read_record(path, model, condition)
        meta = source["metadata"]
        if meta.get("experiment_type") != "goal03_seeded_short_prompt_v2":
            raise ValueError(f"Wrong experiment type: {path}")
        if (meta.get("policy_seed"), meta.get("environment_reset_seed"),
            meta.get("replicate")) != (seed, seed, 1):
            raise ValueError(f"Wrong policy/env seed or replicate: {path}")
        if meta.get("max_steps") != 280 or not (0 < len(actions) <= 280):
            raise ValueError(f"Wrong step limit: {path}")
        if source.get("success_observed") is not True:
            raise ValueError(f"Success flags were not observed: {path}")
        sha = meta.get("supplied_instruction_sha256")
        prompt = meta.get("supplied_task_description")
        if not isinstance(prompt, str) or not isinstance(sha, str):
            raise ValueError(f"Missing supplied prompt or hash: {path}")
        if hashlib.sha256(prompt.encode("utf-8")).hexdigest() != sha:
            raise ValueError(f"Prompt hash mismatch: {path}")
        if condition in sha_by_condition and sha_by_condition[condition] != sha:
            raise ValueError(f"Different prompt for same condition: {path}")
        sha_by_condition[condition] = sha
        count, limit = meta.get("audited_token_count"), meta.get("audited_token_limit")
        if not (isinstance(count, int) and isinstance(limit, int) and 0 < count <= limit):
            raise ValueError(f"Invalid token-audit bounds: {path}")
        for key, previous in (("condition_config_sha256", shared_config_hash),
                              ("token_audit_sha256", shared_audit_hash)):
            value = meta.get(key)
            if not isinstance(value, str) or len(value) != 64:
                raise ValueError(f"Missing {key}: {path}")
            if previous is not None and value != previous:
                raise ValueError(f"Inconsistent {key}: {path}")
        shared_config_hash = meta["condition_config_sha256"]
        shared_audit_hash = meta["token_audit_sha256"]
        qpos = np.asarray(initial["qpos"], dtype=float)
        qvel = np.asarray(initial["qvel"], dtype=float)
        if not qpos.size or not qvel.size or not np.isfinite(qpos).all() or not np.isfinite(qvel).all():
            raise ValueError(f"Invalid initial state: {path}")
        if first_qpos is None:
            first_qpos, first_qvel = qpos, qvel
        elif not (np.array_equal(qpos, first_qpos) and np.array_equal(qvel, first_qvel)):
            raise ValueError(f"Unequal initial state: {path}")
        verified[(model, condition, seed)] = {"path": path, "source": source}
    if len(verified) != 27 or len(set(sha_by_condition.values())) != 3:
        raise ValueError("Incomplete/duplicated condition matrix or identical prompts")
    return verified


def verify_clear_paths(trace_root: Path = TRACE_ROOT,
                       log_root: Path = LOG_ROOT) -> None:
    for model, condition, seed in trials():
        name = trial_name(model, condition, seed)
        if (trace_root / name).exists() or (log_root / f"{name}.log").exists():
            raise FileExistsError(f"Refusing existing Step29 output: {name}")


def replay_all(verified: dict, trace_root: Path = TRACE_ROOT,
               log_root: Path = LOG_ROOT) -> None:
    verify_clear_paths(trace_root, log_root)
    if not REPLAYER.is_file():
        raise FileNotFoundError(REPLAYER)
    env = os.environ.copy()
    env.update({"PYTHONDONTWRITEBYTECODE": "1", "MUJOCO_GL": "egl",
                "PYOPENGL_PLATFORM": "egl", "CUDA_VISIBLE_DEVICES": "0"})
    log_root.mkdir(parents=True, exist_ok=True)
    for n, (model, condition, seed) in enumerate(trials(), start=1):
        name = trial_name(model, condition, seed)
        trace = trace_root / name
        log = log_root / f"{name}.log"
        cmd = [sys.executable, str(REPLAYER), "--model", model,
               "--condition", condition, "--source-result",
               str(verified[(model, condition, seed)]["path"]),
               "--output-dir", str(trace), "--seed", str(seed)]
        print(f"REPLAY {n}/27 {name}", flush=True)
        with log.open("x", encoding="utf-8") as stream:
            proc = subprocess.run(cmd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                  check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Replay failed for {name}, exit={proc.returncode}, log={log}")
        manifest_file = trace / "metrics_manifest.json"
        if not manifest_file.is_file():
            raise RuntimeError(f"Missing replay manifest: {name}")
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        if manifest.get("replay", {}).get("outcome_and_step_trace_match") is not True:
            raise RuntimeError(f"Replay outcome did not match: {name}")
    print("STEP29_ALL_27_REPLAYS_VERIFIED", flush=True)


def build_event_record(model: str, condition: str, seed: int, source: dict,
                       source_file: Path, folder: Path) -> dict:
    manifest_path = folder / "metrics_manifest.json"
    csv_path = folder / "state_timeseries.csv"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for key, value in {"model": model, "condition": condition,
                       "suite": "libero_goal", "task_id": 3, "replay_seed": seed}.items():
        if manifest.get(key) != value:
            raise ValueError(f"Manifest {key} mismatch in {folder}")
    if Path(manifest.get("source_result", "")).resolve() != source_file.resolve():
        raise ValueError(f"Manifest points to wrong source: {folder}")
    if manifest.get("source_sha256") != checksum(source_file):
        raise ValueError(f"Source hash mismatch: {folder}")
    replay = manifest.get("replay") or {}
    if (replay.get("outcome_and_step_trace_match") is not True
        or replay.get("replayed_success") is not source["success"]
        or replay.get("replayed_steps") != source["steps"]):
        raise ValueError(f"Replay/source result mismatch: {folder}")
    rows = read_trace(csv_path)
    if len(rows) != replay.get("sampled_states"):
        raise ValueError(f"State count mismatch: {folder}")
    if replay.get("replayed_steps") not in (len(rows) - 1, len(rows)):
        raise ValueError(f"Invalid sampled states vs steps: {folder}")
    metrics = analyze_rows(rows)
    return {
        "model": model, "condition": condition, "seed": seed,
        "source_success": bool(source["success"]), "source_steps": source["steps"],
        "handle_near_8cm_step": metrics["first_near_handle_by_radius_3steps"]["08cm"],
        "drawer_open_step": metrics["first_drawer_open_step_official"],
        "bowl_near_8cm_step": metrics["first_near_bowl_by_radius_3steps"]["08cm"],
        "bowl_lift_5cm_step": metrics["first_bowl_lift_by_gain_3steps"]["05cm"],
        "max_bowl_z_gain_m": metrics["maximum_bowl_z_gain_m"],
        "last_sampled_bowl_z_gain_m": rows[-1]["bowl_z_gain_m"],
        "min_drawer_qpos_m": metrics["minimum_drawer_qpos_m"],
        "min_handle_distance_m": metrics["minimum_handle_center_distance_m"],
        "min_bowl_distance_m": metrics["minimum_bowl_site_distance_m"],
        "handle_before_bowl": metrics["primary_probe_08cm_near_handle_before_bowl"],
        "drawer_before_lift": metrics["official_drawer_open_before_05cm_sustained_lift"],
        "sampled_states": len(rows), "source_sha256": checksum(source_file),
        "trace_sha256": checksum(csv_path), "manifest_sha256": checksum(manifest_path),
    }


def summarize(verified: dict, trace_root: Path = TRACE_ROOT,
              output_dir: Path = SUMMARY_DIR) -> dict:
    if output_dir.exists():
        raise FileExistsError(f"Refusing existing summary directory: {output_dir}")
    records = []
    for model, condition, seed in trials():
        item = verified[(model, condition, seed)]
        records.append(build_event_record(
            model, condition, seed, item["source"], item["path"],
            trace_root / trial_name(model, condition, seed)))
    counts = []
    for model in MODELS:
        for condition in CONDITIONS:
            subset = [r for r in records if r["model"] == model and r["condition"] == condition]
            counts.append({
                "model": model, "condition": condition, "trials": len(subset),
                "success_count": sum(r["source_success"] for r in subset),
                "drawer_open_count": sum(r["drawer_open_step"] is not None for r in subset),
                "bowl_near_count": sum(r["bowl_near_8cm_step"] is not None for r in subset),
                "bowl_lift_5cm_count": sum(r["bowl_lift_5cm_step"] is not None for r in subset),
            })
    if len(records) != 27 or any(c["trials"] != 3 for c in counts):
        raise RuntimeError("Wrong number of events")
    payload = {
        "schema_version": 1, "task": "libero_goal / 3",
        "conditions": ["base", "control", "extra"], "seeds": list(SEEDS),
        "trial_count": len(records),
        "measurement_rules": {
            "drawer_open_qpos": "< -0.14 (LIBERO criterion)",
            "handle_near": "gripper site to nearest selected handle geom center <= 0.08m for 3 steps",
            "bowl_near": "gripper site to bowl site <= 0.08m for 3 steps",
            "bowl_lift": "bowl site height gain >= 0.05m for 3 steps",
        },
        "limitations": [
            "Proximity and height changes are proxies, not verified contact, grasp, or intent.",
            "Terminal success state is omitted because LeRobot LIBERO auto-resets.",
            "Replay success/step flags match, but exact original MuJoCo state history was not recorded.",
            "Three seeds from one task are exploratory, not evidence of generalized reasoning ability.",
            "CONTROL and EXTRA differ in semantics, not only in externally supplied reasoning.",
        ],
        "counts": counts, "records": records,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    with (output_dir / "event_summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    with (output_dir / "event_analysis.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    for item in counts:
        print(f"MODEL={item['model']} CONDITION={item['condition']} "
              f"SUCCESS={item['success_count']}/3 OPEN={item['drawer_open_count']}/3 "
              f"NEAR_BOWL={item['bowl_near_count']}/3 LIFT5={item['bowl_lift_5cm_count']}/3")
    print("STEP29_27_EVENT_RECORDS_VALIDATED")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("preflight", "replay", "summarize"))
    args = parser.parse_args()
    verified = validate_sources()
    if args.mode == "preflight":
        verify_clear_paths()
        if SUMMARY_DIR.exists():
            raise FileExistsError(f"Summary already exists: {SUMMARY_DIR}")
        print("STEP29_27_SOURCES_AND_OUTPUTS_OK")
    elif args.mode == "replay":
        replay_all(verified)
    else:
        summarize(verified)


if __name__ == "__main__":
    main()
