"""Run one Action Atlas LIBERO episode through the existing EpisodeRecorder.

This script does not edit Action Atlas or LeRobot. It deliberately runs ONE
model and ONE episode per invocation to keep GPU use bounded and auditable.
"""

import argparse
from pathlib import Path
import sys
import time

from episode_recorder import EpisodeRecorder


CHECKPOINTS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned",
    "xvla": "lerobot/xvla-libero",
}


def run(model: str, max_steps: int, result_path: Path) -> None:
    action_atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not action_atlas_root.is_dir():
        raise FileNotFoundError(f"Action Atlas directory missing: {action_atlas_root}")
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {result_path}")

    # Importing from the existing clone is intentional; no files are changed.
    sys.path.insert(0, str(action_atlas_root))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter(model)
    env = None
    recorder = None

    print(f"MODEL: {model}", flush=True)
    print("TASK: libero_spatial / 0", flush=True)
    print(f"MAX_STEPS: {max_steps}", flush=True)
    print(f"RESULT_PATH: {result_path}", flush=True)

    try:
        adapter.load_model(device="cuda:0")
        env, task_description, _ = adapter.create_env(
            0,
            suite="libero_spatial",
            resolution=256,
            max_steps=max_steps,
        )
        recorder = EpisodeRecorder(env)

        started = time.perf_counter()
        adapter_result = adapter.run_episode(
            recorder,
            task_description,
            max_steps=max_steps,
        )
        elapsed = time.perf_counter() - started

        metadata = {
            "model": model,
            "checkpoint": CHECKPOINTS[model],
            "benchmark": "LIBERO",
            "suite": "libero_spatial",
            "task_id": 0,
            "task_description": str(task_description),
            "observation_resolution": 256,
            "max_steps": max_steps,
            "elapsed_seconds_episode_call": round(elapsed, 4),
            "seed_policy": (
                "adapter does not pass a seed to env.reset"
                if model == "smolvla"
                else "adapter default seed=42"
            ),
            "control_mode": "absolute" if model == "xvla" else "relative",
            "initial_state": "first reset of newly created task-0 environment",
            "experiment_type": "recorder_integration_smoke_test",
        }
        summary = recorder.summary(metadata)

        # Fail rather than silently emit misleading or incomplete results.
        if summary["explicit_reset_calls"] != 1:
            raise RuntimeError(
                "Expected exactly one adapter-triggered reset; "
                f"got {summary['explicit_reset_calls']}"
            )
        if not (0 < summary["steps"] <= max_steps):
            raise RuntimeError(f"Unexpected step count: {summary['steps']}")
        if not summary["success_observed"]:
            raise RuntimeError("No is_success field observed from the environment")
        if any(row["is_success"] is None for row in summary["trajectory"]):
            raise RuntimeError("is_success missing at one or more steps")
        if any(len(row["environment_action_7d"]) != 7 for row in summary["trajectory"]):
            raise RuntimeError("Non-7D environment action recorded")

        # Return types vary among adapters; do not mistake them for ground truth.
        print(f"ADAPTER_RETURN_TYPE: {type(adapter_result).__name__}", flush=True)
        print(f"RECORDED_STEPS: {summary['steps']}", flush=True)
        print(f"RECORDED_SUCCESS: {summary['success']}", flush=True)
        print(f"OBSERVED_SUCCESS_FIELD: {summary['success_observed']}", flush=True)
        print(f"EXPLICIT_RESET_CALLS: {summary['explicit_reset_calls']}", flush=True)
        print(f"EPISODE_CALL_SECONDS: {elapsed:.2f}", flush=True)

        recorder.save_json(result_path, metadata=metadata)
        print("RECORDING_INTEGRATION_OK", flush=True)
    finally:
        try:
            if recorder is not None:
                recorder.close()
            elif env is not None:
                env.close()
        except Exception as exc:
            print(f"CLOSE_WARNING: {exc!r}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CHECKPOINTS))
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument(
        "--result",
        type=Path,
        help="Output JSON path (must not already exist)",
    )
    args = parser.parse_args()

    if not (1 <= args.max_steps <= 300):
        parser.error("--max-steps must be between 1 and 300")

    result = args.result or Path("results/theme2_eval/recorder_smoke") / (
        f"{args.model}_libero_spatial_task0.json"
    )
    run(args.model, args.max_steps, result)


if __name__ == "__main__":
    main()
