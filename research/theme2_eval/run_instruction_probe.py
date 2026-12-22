"""Run a single LIBERO instruction-input probe without editing Action Atlas.

Use --condition base for the original LIBERO task text, and --condition extra
with an externally authored UTF-8 text file to append extra information.
Each invocation runs a single model and episode. No built-in reasoning content
is assumed or selected by this script.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import time

from episode_recorder import EpisodeRecorder


CHECKPOINTS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned",
    "xvla": "lerobot/xvla-libero",
}


def compose_task_description(base_description: str, condition: str, extra_text: str | None = None) -> str:
    """Return the exact string to be supplied as adapter.run_episode task_desc."""
    if not isinstance(base_description, str) or not base_description.strip():
        raise ValueError("A nonempty original task description is required")
    if condition == "base":
        if extra_text is not None:
            raise ValueError("BASE condition must not contain extra information")
        return base_description  # Preserve the benchmark instruction byte-for-byte.
    if condition != "extra":
        raise ValueError(f"Unknown condition: {condition}")
    if not isinstance(extra_text, str) or not extra_text.strip():
        raise ValueError("EXTRA condition requires a nonempty additional-information text")
    return base_description + "\n\nAdditional information:\n" + extra_text.strip()


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(model: str, condition: str, extra_info_path: Path | None,
        result_path: Path, max_steps: int) -> None:
    atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas_root.is_dir():
        raise FileNotFoundError(f"Action Atlas directory missing: {atlas_root}")
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {result_path}")

    extra_text = None
    if condition == "extra":
        if extra_info_path is None:
            raise ValueError("--extra-info-file is required for --condition extra")
        extra_text = extra_info_path.read_text(encoding="utf-8")
        if not extra_text.strip():
            raise ValueError("Additional-information file is empty")
    elif extra_info_path is not None:
        raise ValueError("Do not specify --extra-info-file for --condition base")

    sys.path.insert(0, str(atlas_root))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter(model)
    env = None
    recorder = None
    print(f"MODEL: {model}", flush=True)
    print("TASK: libero_spatial / 0", flush=True)
    print(f"CONDITION: {condition}", flush=True)
    print(f"MAX_STEPS: {max_steps}", flush=True)
    print(f"RESULT_PATH: {result_path}", flush=True)

    try:
        adapter.load_model(device="cuda:0")
        env, base_description, _ = adapter.create_env(
            0, suite="libero_spatial", resolution=256, max_steps=max_steps,
        )
        supplied_description = compose_task_description(
            str(base_description), condition, extra_text,
        )
        recorder = EpisodeRecorder(env)
        print("INPUT_SHA256:", text_digest(supplied_description), flush=True)
        print("INPUT_CHARS:", len(supplied_description), flush=True)

        begin = time.perf_counter()
        adapter_return = adapter.run_episode(
            recorder, supplied_description, max_steps=max_steps,
        )
        elapsed = time.perf_counter() - begin
        metadata = {
            "model": model,
            "checkpoint": CHECKPOINTS[model],
            "benchmark": "LIBERO",
            "suite": "libero_spatial",
            "task_id": 0,
            "condition": condition,
            "base_task_description": str(base_description),
            "additional_information": extra_text.strip() if extra_text is not None else None,
            "supplied_task_description": supplied_description,
            "supplied_task_sha256": text_digest(supplied_description),
            "observation_resolution": 256,
            "max_steps": max_steps,
            "elapsed_seconds_episode_call": round(elapsed, 4),
            "seed_policy": (
                "adapter reset without explicit seed"
                if model == "smolvla" else "adapter default seed=42"
            ),
            "initial_state": "first reset of newly created task-0 environment",
            "control_mode": "absolute" if model == "xvla" else "relative",
            "experiment_type": "instruction_input_probe",
            "caution": "Passing text into adapter does not prove it survives model tokenization.",
        }
        summary = recorder.summary(metadata)
        if summary["explicit_reset_calls"] != 1:
            raise RuntimeError("Unexpected explicit reset count")
        if not (0 < summary["steps"] <= max_steps):
            raise RuntimeError("Unexpected number of recorded steps")
        if not summary["success_observed"]:
            raise RuntimeError("Environment is_success field was not recorded")
        if any(len(row["environment_action_7d"]) != 7 for row in summary["trajectory"]):
            raise RuntimeError("An environment action was not 7-dimensional")
        if any(row["is_success"] is None for row in summary["trajectory"]):
            raise RuntimeError("Some environment steps lack success metadata")

        print("ADAPTER_RETURN_TYPE:", type(adapter_return).__name__, flush=True)
        print("RECORDED_STEPS:", summary["steps"], flush=True)
        print("RECORDED_SUCCESS:", summary["success"], flush=True)
        print("EXPLICIT_RESET_CALLS:", summary["explicit_reset_calls"], flush=True)
        print("EPISODE_CALL_SECONDS:", round(elapsed, 2), flush=True)
        recorder.save_json(result_path, metadata=metadata)
        print("INSTRUCTION_PROBE_RECORD_OK", flush=True)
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
    parser.add_argument("--model", choices=sorted(CHECKPOINTS), required=True)
    parser.add_argument("--condition", choices=("base", "extra"), required=True)
    parser.add_argument("--extra-info-file", type=Path)
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()
    if not (1 <= args.max_steps <= 300):
        parser.error("--max-steps must be between 1 and 300")
    if args.condition == "extra" and args.extra_info_file is None:
        parser.error("--extra-info-file is required for extra condition")
    if args.condition == "base" and args.extra_info_file is not None:
        parser.error("--extra-info-file is only valid for extra condition")
    run(args.model, args.condition, args.extra_info_file, args.result, args.max_steps)


if __name__ == "__main__":
    main()
