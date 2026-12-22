"""Run one LIBERO candidate BASE episode with the unchanged benchmark instruction.

Designed to coexist with, not modify, Action Atlas, LeRobot, or LIBERO.
One invocation loads exactly one VLA and runs at most max_steps environment steps.
The task description is checked against the previously surveyed catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from episode_recorder import EpisodeRecorder


CHECKPOINTS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned",
    "xvla": "lerobot/xvla-libero",
}


def catalog_description(path: Path, suite: str, task_id: int) -> str:
    with path.open(encoding="utf-8") as handle:
        catalog = json.load(handle)
    if catalog.get("task_order_index") != 0:
        raise ValueError("This experiment requires task_order_index=0")
    for item in catalog.get("suites", []):
        if item.get("name") == suite:
            for task in item.get("tasks", []):
                if task.get("task_id") == task_id:
                    instruction = task.get("instruction")
                    if not isinstance(instruction, str) or not instruction.strip():
                        raise ValueError("Catalog instruction is missing or blank")
                    return instruction
    raise ValueError(f"Task not found in catalog: {suite}/{task_id}")


def initial_state_from_environment(env) -> dict:
    """Capture the state AFTER the adapter explicitly calls reset()."""
    inner = env.envs[0] if hasattr(env, "envs") else env
    inner = inner.unwrapped if hasattr(inner, "unwrapped") else inner
    sim = inner._env.sim
    qpos = np.asarray(sim.data.qpos).copy()
    qvel = np.asarray(sim.data.qvel).copy()
    return {
        "qpos": qpos.astype(float).tolist(),
        "qvel": qvel.astype(float).tolist(),
        "qpos_sha256": hashlib.sha256(qpos.tobytes()).hexdigest(),
        "qvel_sha256": hashlib.sha256(qvel.tobytes()).hexdigest(),
        "init_state_id_after_explicit_reset": int(inner.init_state_id),
    }


class InitialStateRecorder(EpisodeRecorder):
    def __init__(self, env):
        super().__init__(env)
        self.initial_state = None

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        self.initial_state = initial_state_from_environment(self.env)
        return result


def validate_summary(summary: dict, max_steps: int) -> None:
    if summary.get("explicit_reset_calls") != 1:
        raise RuntimeError("Expected exactly one explicit adapter reset")
    rows = summary.get("trajectory", [])
    if not (0 < len(rows) <= max_steps) or len(rows) != summary.get("steps"):
        raise RuntimeError("Recorded step count is invalid")
    if not summary.get("success_observed"):
        raise RuntimeError("The environment did not report is_success")
    if any(row.get("is_success") is None for row in rows):
        raise RuntimeError("At least one step has no success field")
    if any(len(row.get("environment_action_7d", [])) != 7 for row in rows):
        raise RuntimeError("At least one environment action is not 7D")


def run(model: str, suite: str, task_id: int, catalog: Path,
        max_steps: int, result_path: Path) -> None:
    atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas_root.is_dir():
        raise FileNotFoundError(f"Missing Action Atlas directory: {atlas_root}")
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite result: {result_path}")

    # Validate task metadata before costly model loading.
    expected_description = catalog_description(catalog, suite, task_id)
    print(f"MODEL: {model}", flush=True)
    print(f"TASK: {suite} / {task_id}", flush=True)
    print("CONDITION: base", flush=True)
    print(f"MAX_STEPS: {max_steps}", flush=True)
    print(f"CATALOG_INSTRUCTION: {expected_description}", flush=True)
    print(f"RESULT_PATH: {result_path}", flush=True)

    sys.path.insert(0, str(atlas_root))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter(model)
    env = None
    recorder = None
    try:
        adapter.load_model(device="cuda:0")
        env, actual_description, _ = adapter.create_env(
            task_id, suite=suite, resolution=256, max_steps=max_steps,
        )
        if actual_description != expected_description:
            raise RuntimeError(
                "Adapter instruction does not match the surveyed catalog: "
                f"adapter={actual_description!r} catalog={expected_description!r}"
            )
        recorder = InitialStateRecorder(env)
        started = time.perf_counter()
        adapter_return = adapter.run_episode(
            recorder, actual_description, max_steps=max_steps, seed=42,
        )
        elapsed = time.perf_counter() - started
        summary = recorder.summary()
        validate_summary(summary, max_steps)
        if recorder.initial_state is None:
            raise RuntimeError("No initial state was captured at reset")

        metadata = {
            "experiment_type": "candidate_baseline_feasibility_smoke_test",
            "model": model,
            "checkpoint": CHECKPOINTS[model],
            "suite": suite,
            "task_id": task_id,
            "task_order_index": 0,
            "condition": "base",
            "task_description": expected_description,
            "supplied_instruction_sha256": hashlib.sha256(
                actual_description.encode("utf-8")
            ).hexdigest(),
            "max_steps": max_steps,
            "resolution": 256,
            "requested_seed": 42,
            "reset_seed_note": (
                "SmolVLA adapter calls reset() without explicit seed"
                if model == "smolvla" else
                "Adapter receives seed=42 and passes it to env.reset()"
            ),
            "control_mode": "absolute" if model == "xvla" else "relative",
            "initial_state": recorder.initial_state,
            "episode_call_seconds": round(elapsed, 4),
            "interpretation": "One smoke trial; not a model performance comparison",
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        recorder.save_json(result_path, metadata=metadata)

        print("ADAPTER_RETURN_TYPE:", type(adapter_return).__name__, flush=True)
        print("INITIAL_QPOS_SHA256:", recorder.initial_state["qpos_sha256"], flush=True)
        print("RECORDED_STEPS:", summary["steps"], flush=True)
        print("RECORDED_SUCCESS:", summary["success"], flush=True)
        print("OBSERVED_SUCCESS_FIELD:", summary["success_observed"], flush=True)
        print("EXPLICIT_RESET_CALLS:", summary["explicit_reset_calls"], flush=True)
        print("EPISODE_CALL_SECONDS:", round(elapsed, 2), flush=True)
        print("CANDIDATE_BASELINE_RECORD_OK", flush=True)
    finally:
        try:
            if recorder is not None:
                recorder.close()
            elif env is not None:
                env.close()
        except Exception as exc:
            print(f"CLOSE_WARNING: {exc!r}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CHECKPOINTS))
    parser.add_argument("--suite", choices=("libero_spatial", "libero_goal", "libero_10", "libero_object"), required=True)
    parser.add_argument("--task-id", type=int, required=True)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if not (0 <= args.task_id < 10):
        parser.error("--task-id must be in [0, 9]")
    if not (1 <= args.max_steps <= 300):
        parser.error("--max-steps must be in [1, 300]")
    run(args.model, args.suite, args.task_id, args.catalog, args.max_steps, args.result)


if __name__ == "__main__":
    main()
