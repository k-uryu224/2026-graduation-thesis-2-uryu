"""Step 34-3c: one real-environment recording-bridge smoke run.

Runs exactly one model (SmolVLA / pi0.5 / X-VLA) on the existing
LIBERO-Spatial Task 0 for at most 10 steps through the step 34-3b
RecordingBridge, saves the episode JSON without overwriting, validates it
against the data contract, and prints a machine-readable summary.

This is a wiring check only. It is not a capability comparison and must
not be used as evidence about information utilization or classification
validity. Existing Action Atlas / LeRobot / LIBERO code is not modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time
import traceback

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
ATLAS_ROOT = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
SUITE = "libero_spatial"
TASK_ID = 0
MAX_STEPS = 10
SEED = 42
CATALOG = REPO_ROOT / "results/theme2_eval/task_inventory/libero_catalog_v1.json"
OUTPUT_DIR = (REPO_ROOT / "results/theme2_eval/reasoning_transfer_smoke"
              / "libero_spatial_task0_10step")
CHECKPOINTS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned",
    "xvla": "lerobot/xvla-libero",
}
CONTROL_MODES = {"smolvla": "relative", "pi05": "relative", "xvla": "absolute"}

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(ATLAS_ROOT))


def catalog_instruction() -> str:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    if catalog.get("task_order_index") != 0:
        raise ValueError("Catalog task_order_index is not 0")
    for suite in catalog.get("suites", []):
        if suite.get("name") == SUITE:
            for task in suite.get("tasks", []):
                if task.get("task_id") == TASK_ID:
                    instruction = task.get("instruction")
                    if isinstance(instruction, str) and instruction.strip():
                        return instruction
    raise ValueError(f"Task not found in catalog: {SUITE}/{TASK_ID}")


def seed_everything(seed: int) -> None:
    """Seed available RNGs; does not promise bitwise GPU determinism."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def locate_init_state_id(env) -> tuple[int, str]:
    candidates = []
    envs = getattr(env, "envs", None)
    if envs:
        candidates.append(envs[0])
    candidates.append(env)
    for candidate in candidates:
        for obj in (candidate, getattr(candidate, "unwrapped", None)):
            if obj is not None and hasattr(obj, "init_state_id"):
                return int(obj.init_state_id), type(obj).__name__
    raise RuntimeError("Cannot locate init_state_id on env; refusing to guess")


def inner_env(env):
    envs = getattr(env, "envs", None)
    if envs:
        inner = getattr(envs[0], "_env", None)
        if inner is not None and inner is not env:
            return inner
    inner = getattr(env, "_env", None)
    if inner is not None and inner is not env:
        return inner
    return None


def own_attrs(obj, names) -> dict:
    if obj is None:
        return {}
    return {name: name in vars(obj) for name in names}


def run(model: str) -> dict:
    from experiments.model_adapters import get_adapter
    from research.reasoning_transfer.adapters.action_atlas_recording import (
        RecordingBridge,
    )
    from research.reasoning_transfer.recording.episode_recorder import (
        EpisodeRecorder,
    )
    from research.reasoning_transfer.validation import validate_episode

    run_id = f"step34-3c-{model}-libero-spatial-task0-10step"
    episode_path = OUTPUT_DIR / f"{run_id}.json"
    summary_path = OUTPUT_DIR / f"{run_id}.summary.json"
    for path in (episode_path, summary_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    if not ATLAS_ROOT.is_dir():
        raise FileNotFoundError(f"Action Atlas not found: {ATLAS_ROOT}")
    expected_instruction = catalog_instruction()
    adapter_file = ATLAS_ROOT / "experiments" / "model_adapters.py"
    adapter_sha = hashlib.sha256(adapter_file.read_bytes()).hexdigest()

    print(f"MODEL: {model}", flush=True)
    print(f"RUN_ID: {run_id}", flush=True)
    print(f"INSTRUCTION: {expected_instruction}", flush=True)
    print(f"OUTPUT_DIR: {OUTPUT_DIR}", flush=True)

    adapter = get_adapter(model)
    env = None
    seeded_reset_calls = 0
    reset_seed_seen: list = []
    trial_holder: dict = {}
    hook_own_before: dict = {}
    hook_own_after: dict = {}
    load_started = time.perf_counter()
    try:
        adapter.load_model(device="cuda:0")
        load_seconds = round(time.perf_counter() - load_started, 4)
        env, actual_instruction, _ = adapter.create_env(
            TASK_ID, suite=SUITE, resolution=256, max_steps=MAX_STEPS)
        if actual_instruction != expected_instruction:
            raise ValueError(
                "Adapter instruction differs from catalog: "
                f"adapter={actual_instruction!r} catalog={expected_instruction!r}")
        print(f"LOAD_SECONDS: {load_seconds}", flush=True)
        print(f"ENV_TYPE: {type(env).__name__}", flush=True)

        # Seed wrapper under the bridge hook: enforces env seed even when an
        # adapter calls reset() without one (SmolVLA), then re-seeds policy
        # RNGs after reset. Same method as the step 25-28 seeded runner.
        original_reset = env.reset
        reset_had_own = "reset" in vars(env)
        reset_own_value = vars(env).get("reset")

        def seeded_reset(*args, **kwargs):
            nonlocal seeded_reset_calls
            if args:
                raise ValueError("Unsupported positional reset arguments")
            reset_seed_seen.append(kwargs.get("seed"))
            if kwargs.get("seed") is not None and int(kwargs["seed"]) != SEED:
                raise ValueError("Adapter reset seed differs from required seed")
            kwargs["seed"] = SEED
            result = original_reset(**kwargs)
            seed_everything(SEED)
            seeded_reset_calls += 1
            return result

        env.reset = seeded_reset

        def recorder_factory(initial_state: dict) -> EpisodeRecorder:
            init_index, init_source = locate_init_state_id(env)
            trial = {
                "schema_version": "1.0",
                "classification_version": "1.0",
                "run_id": run_id,
                "model": model,
                "checkpoint": CHECKPOINTS[model],
                "checkpoint_revision": None,
                "adapter_revision": adapter_sha,
                "environment_revision": None,
                "suite": SUITE,
                "task_id": TASK_ID,
                "condition_id": "smoke-base",
                "pair_id": "step34-3c-libero-spatial-task0",
                "policy_seed": SEED,
                "environment_seed": SEED,
                "max_steps": MAX_STEPS,
                "initial_state": {
                    "index": init_index,
                    "qpos": list(initial_state["qpos"]),
                    "qvel": list(initial_state["qvel"]),
                },
                "control_mode": CONTROL_MODES[model],
                "original_instruction": expected_instruction,
                "supplied_instruction": actual_instruction,
                "supplied_instruction_sha256": hashlib.sha256(
                    actual_instruction.encode("utf-8")).hexdigest(),
                "information": [],
                "environment_metadata": None,
            }
            trial_holder["trial"] = trial
            trial_holder["init_state_id_source"] = init_source
            return EpisodeRecorder(trial)

        bridge = RecordingBridge(adapter, recorder_factory=recorder_factory)
        inner = inner_env(env)
        hook_own_before = {
            "adapter": own_attrs(adapter, ["prepare_batch"]),
            "policy": own_attrs(
                adapter.policy,
                ["select_action", "_get_action_chunk", "predict_action_chunk"]),
            "env": own_attrs(env, ["reset", "step"]),
            "inner": own_attrs(inner, ["step"]),
        }
        seed_everything(SEED)
        episode_started = time.perf_counter()
        result = bridge.run_episode(
            env, actual_instruction, max_steps=MAX_STEPS, seed=SEED)
        episode_seconds = round(time.perf_counter() - episode_started, 4)

        # Capture hook state before removing the seed wrapper so this
        # compares the bridge-restored, wrapper-inclusive state.
        hook_own_after = {
            "adapter": own_attrs(adapter, ["prepare_batch"]),
            "policy": own_attrs(
                adapter.policy,
                ["select_action", "_get_action_chunk", "predict_action_chunk"]),
            "env": own_attrs(env, ["reset", "step"]),
            "inner": own_attrs(inner, ["step"]),
        }
        # Remove the seed wrapper, restoring the env's original reset state.
        if reset_had_own:
            env.reset = reset_own_value
        elif "reset" in vars(env):
            delattr(env, "reset")
        # Separately verify no seed-wrapper instance attribute remains
        # (or that the original own attribute was restored unchanged).
        if ("reset" in vars(env)) != reset_had_own or (
            reset_had_own and vars(env).get("reset") is not reset_own_value
        ):
            raise RuntimeError(
                "Seed wrapper removal mismatch: "
                f"reset_had_own={reset_had_own} "
                f"reset_own_after_removal={'reset' in vars(env)}")
        hooks_restored = hook_own_before == hook_own_after
        if not hooks_restored:
            raise RuntimeError(
                f"Hook restoration mismatch: before={hook_own_before} "
                f"after={hook_own_after}")
        if seeded_reset_calls < 1:
            raise RuntimeError("Seeded reset wrapper was never called")

        recorder = bridge.recorder
        if recorder is None:
            raise RuntimeError("Bridge recorder was not created (reset not seen)")
        bundle = recorder.finalize(OUTPUT_DIR)

        saved = json.loads(episode_path.read_text(encoding="utf-8"))
        validate_episode(saved["trial"], saved["calls"], saved["steps"],
                         saved["outcome"])
        steps = saved["steps"]
        calls = saved["calls"]
        continuity_ok = True
        previous = saved["trial"]["initial_state"]
        for step in steps:
            for field in ("qpos", "qvel"):
                if step["state_before"][field] != previous[field]:
                    continuity_ok = False
            previous = step["state_after"]

        gpu_allocated_mb = gpu_reserved_mb = None
        try:
            import torch
            if torch.cuda.is_available():
                gpu_allocated_mb = round(
                    torch.cuda.memory_allocated() / 1024**2, 1)
                gpu_reserved_mb = round(
                    torch.cuda.memory_reserved() / 1024**2, 1)
        except Exception:
            pass

        summary = {
            "step": "34-3c",
            "model": model,
            "run_id": run_id,
            "checkpoint": CHECKPOINTS[model],
            "suite": SUITE,
            "task_id": TASK_ID,
            "instruction": actual_instruction,
            "max_steps": MAX_STEPS,
            "policy_seed": SEED,
            "environment_seed": SEED,
            "seed_method": (
                "env.reset(seed=42) enforced by wrapper under bridge hook "
                "(adapter passes seed for pi05/xvla, wrapper adds it for "
                "smolvla); random/numpy/torch/torch.cuda re-seeded with 42 "
                "after reset and before run_episode"),
            "adapter_reset_seed_argument": reset_seed_seen[0] if reset_seed_seen else None,
            "seeded_reset_calls": seeded_reset_calls,
            "load_seconds": load_seconds,
            "episode_seconds": episode_seconds,
            "adapter_result_success": bool(result.get("success"))
                if isinstance(result, dict) else None,
            "adapter_result_steps": int(result.get("steps"))
                if isinstance(result, dict) and result.get("steps") is not None
                else None,
            "recorded_steps": len(steps),
            "policy_calls": len(calls),
            "policy_call_steps": [c["step"] for c in calls],
            "new_action_chunk_flags": [c["new_action_chunk"] for c in calls],
            "step_policy_call_ids": [s["policy_call_id"] for s in steps],
            "token_capture_statuses": [c["capture_status"] for c in calls],
            "token_counts": [
                len(c["input_ids"]) if c["input_ids"] is not None else None
                for c in calls],
            "attention_mask_lengths": [
                len(c["attention_mask"]) if c["attention_mask"] is not None
                else None for c in calls],
            "native_action_dims": sorted({len(s["native_action"]) for s in steps}),
            "environment_action_dims": sorted(
                {len(s["environment_action_7d"]) for s in steps}),
            "qpos_dim": len(saved["trial"]["initial_state"]["qpos"]),
            "qvel_dim": len(saved["trial"]["initial_state"]["qvel"]),
            "initial_state_index": saved["trial"]["initial_state"]["index"],
            "init_state_id_source": trial_holder.get("init_state_id_source"),
            "initial_qpos_sha256": hashlib.sha256(
                np.asarray(saved["trial"]["initial_state"]["qpos"],
                           dtype=np.float64).tobytes()).hexdigest(),
            "state_continuity_exact": continuity_ok,
            "terminated_flags": [s["terminated"] for s in steps],
            "truncated_flags": [s["truncated"] for s in steps],
            "environment_success_values": [
                s["environment_success"] for s in steps],
            "outcome": saved["outcome"],
            "validation": "validate_episode OK on saved JSON",
            "hooks_restored": hooks_restored,
            "gpu_memory_allocated_mb_in_process": gpu_allocated_mb,
            "gpu_memory_reserved_mb_in_process": gpu_reserved_mb,
            "episode_path": str(episode_path.relative_to(REPO_ROOT)),
            "episode_bytes": episode_path.stat().st_size,
            "episode_sha256": hashlib.sha256(
                episode_path.read_bytes()).hexdigest(),
            "interpretation": (
                "Recording-path smoke test only; not a capability "
                "comparison or classification-validity evidence"),
        }
        with summary_path.open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        summary["summary_path"] = str(summary_path.relative_to(REPO_ROOT))
        summary["summary_bytes"] = summary_path.stat().st_size
        summary["summary_sha256"] = hashlib.sha256(
            summary_path.read_bytes()).hexdigest()
        print("SUMMARY_JSON: " + json.dumps(summary, ensure_ascii=False),
              flush=True)
        print("STEP34_3C_MODEL_OK", flush=True)
        return summary
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                print(f"CLOSE_WARNING: {exc!r}", file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=sorted(CHECKPOINTS))
    args = parser.parse_args()
    try:
        run(args.model)
    except Exception:
        traceback.print_exc()
        print("STEP34_3C_MODEL_FAILED", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
