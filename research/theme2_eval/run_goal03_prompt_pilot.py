"""Frozen-condition LIBERO-Goal/03 CONTROL/EXTRA pilot.

Existing Action Atlas, LeRobot, and LIBERO source files are not modified.
The original BASE trials are reused; each new invocation runs ONE episode.
This is a feasibility probe, not evidence of causal reasoning transfer.

Run `--preflight` without GPU before running a model.
Run `--summarize` after all six newly planned episodes are complete.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from run_candidate_baseline import (
    CHECKPOINTS,
    InitialStateRecorder,
    catalog_description,
    validate_summary,
)
from run_instruction_probe import compose_task_description, text_digest

SUITE = "libero_goal"
TASK_ID = 3
MAX_STEPS = 280
CONDITIONS = ("control", "extra")
MODELS = ("smolvla", "pi05", "xvla")
RESOLUTION = 256
CONFIG_FILE = Path(__file__).with_name("goal03_conditions_v1.json")
CATALOG = Path("results/theme2_eval/task_inventory/libero_catalog_v1.json")
BASE_DIR = Path("results/theme2_eval/candidate_baseline/libero_goal_task03")
OUTPUT_DIR = Path("results/theme2_eval/instruction_pilot/libero_goal_task03_v1")


def load_conditions(path: Path = CONFIG_FILE) -> dict:
    with path.open(encoding="utf-8") as f:
        config = json.load(f)
    if (config.get("suite"), config.get("task_id"), config.get("schema_version")) != (SUITE, TASK_ID, 1):
        raise ValueError("Incorrect condition config suite/task/version")
    if set(config.get("conditions", {})) != set(CONDITIONS):
        raise ValueError("Expect exactly CONTROL and EXTRA")
    for condition in CONDITIONS:
        entry = config["conditions"][condition]
        text = entry.get("text")
        if not isinstance(text, str) or not text.strip() or text.strip() != text:
            raise ValueError(f"Missing or padded text for {condition}")
    return config


def baseline_record(path: Path, model: str, expected_description: str) -> dict:
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    meta = data.get("metadata", {})
    required = {
        "model": model, "suite": SUITE, "task_id": TASK_ID,
        "condition": "base", "task_description": expected_description,
        "max_steps": MAX_STEPS,
    }
    for key, value in required.items():
        if meta.get(key) != value:
            raise ValueError(f"{model}: BASE {key} mismatch: {meta.get(key)!r}")
    initial = meta.get("initial_state") or {}
    for name in ("qpos", "qvel"):
        arr = np.asarray(initial.get(name), dtype=float)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"{model}: invalid baseline {name}")
    if not isinstance(data.get("success"), bool) or not isinstance(data.get("steps"), int):
        raise ValueError(f"{model}: invalid BASE outcome")
    return data


def compare_initial_states(baseline: dict, actual: dict, tolerance: float = 1e-6) -> dict:
    out = {}
    for name in ("qpos", "qvel"):
        a = np.asarray(baseline[name], dtype=float)
        b = np.asarray(actual[name], dtype=float)
        if a.shape != b.shape or a.ndim != 1 or a.size == 0:
            raise RuntimeError(f"Initial {name} shape mismatch {a.shape} / {b.shape}")
        diff = float(np.max(np.abs(a - b)))
        if not np.isfinite(diff) or diff > tolerance:
            raise RuntimeError(f"Initial {name} differs from BASE: {diff}")
        out[name + "_max_abs_diff"] = diff
    id_base = baseline.get("init_state_id_after_explicit_reset")
    id_actual = actual.get("init_state_id_after_explicit_reset")
    if id_base is not None and id_base != id_actual:
        raise RuntimeError("LIBERO initial state index differs from BASE")
    return out


class GuardedRecorder(InitialStateRecorder):
    """Abort after reset, before inference, if the BASE state differs."""

    def __init__(self, env, reference_initial: dict):
        super().__init__(env)
        self.reference_initial = reference_initial
        self.initial_diffs = None

    def reset(self, *args, **kwargs):
        observation = super().reset(*args, **kwargs)
        self.initial_diffs = compare_initial_states(self.reference_initial, self.initial_state)
        return observation


def prompt_for(base: str, config: dict, condition: str) -> str:
    if condition not in CONDITIONS:
        raise ValueError("Condition must be control or extra")
    return compose_task_description(base, "extra", config["conditions"][condition]["text"])


def preflight() -> None:
    config = load_conditions()
    desc = catalog_description(CATALOG, SUITE, TASK_ID)
    existing = {
        model: baseline_record(BASE_DIR / f"{model}_base.json", model, desc)
        for model in MODELS
    }
    initial = existing[MODELS[0]]["metadata"]["initial_state"]
    for model in MODELS[1:]:
        diffs = compare_initial_states(initial, existing[model]["metadata"]["initial_state"])
        print(f"BASE_INITIAL_STATE {model}: {diffs}")

    print(f"SUITE: {SUITE} / {TASK_ID}")
    print("BASE_TEXT:", desc)
    print("BASE_SHA256:", text_digest(desc))
    print("CONFIG_SHA256:", hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest())
    for condition in CONDITIONS:
        extra = config["conditions"][condition]["text"]
        supplied = prompt_for(desc, config, condition)
        print(f"\nCONDITION: {condition}")
        print("ADDITIONAL_TEXT:", extra)
        print("ADDITIONAL_WORDS:", len(extra.split()))
        print("FULL_INPUT_CHARS:", len(supplied))
        print("FULL_INPUT_SHA256:", text_digest(supplied))
        print("PURPOSE:", config["conditions"][condition]["purpose"])
    print("PREFLIGHT_NOTE: tokenizer survival has not yet been verified")
    print("STEP20_PROMPT_PREFLIGHT_OK")


def execute(model: str, condition: str) -> None:
    config = load_conditions()
    expected_desc = catalog_description(CATALOG, SUITE, TASK_ID)
    baseline_path = BASE_DIR / f"{model}_base.json"
    baseline = baseline_record(baseline_path, model, expected_desc)
    result_path = OUTPUT_DIR / f"{model}_{condition}.json"
    if result_path.exists():
        raise FileExistsError(f"Will not overwrite {result_path}")
    atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas_root.is_dir():
        raise FileNotFoundError(f"Action Atlas missing: {atlas_root}")

    sys.path.insert(0, str(atlas_root))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter(model)
    env = None
    recorder = None
    print(f"MODEL: {model}", flush=True)
    print(f"TASK: {SUITE} / {TASK_ID}", flush=True)
    print(f"CONDITION: {condition}", flush=True)
    print(f"MAX_STEPS: {MAX_STEPS}", flush=True)
    print(f"RESULT_PATH: {result_path}", flush=True)
    try:
        adapter.load_model(device="cuda:0")
        env, actual_desc, _ = adapter.create_env(
            TASK_ID, suite=SUITE, resolution=RESOLUTION, max_steps=MAX_STEPS
        )
        if actual_desc != expected_desc:
            raise RuntimeError("Adapter task text does not match catalog")
        supplied_desc = prompt_for(actual_desc, config, condition)
        recorder = GuardedRecorder(env, baseline["metadata"]["initial_state"])
        start = time.perf_counter()
        adapter_return = adapter.run_episode(
            recorder, supplied_desc, max_steps=MAX_STEPS, seed=42
        )
        elapsed = round(time.perf_counter() - start, 4)
        summary = recorder.summary()
        validate_summary(summary, MAX_STEPS)
        if recorder.initial_state is None or recorder.initial_diffs is None:
            raise RuntimeError("Initial state was not checked")
        metadata = {
            "experiment_type": "goal03_prompt_pilot_v1",
            "model": model,
            "checkpoint": CHECKPOINTS[model],
            "suite": SUITE,
            "task_id": TASK_ID,
            "task_order_index": 0,
            "condition": condition,
            "task_description": expected_desc,
            "additional_information": config["conditions"][condition]["text"],
            "condition_purpose": config["conditions"][condition]["purpose"],
            "supplied_task_description": supplied_desc,
            "supplied_instruction_sha256": text_digest(supplied_desc),
            "condition_config_sha256": hashlib.sha256(CONFIG_FILE.read_bytes()).hexdigest(),
            "max_steps": MAX_STEPS,
            "resolution": RESOLUTION,
            "requested_seed": 42,
            "reset_seed_note": (
                "SmolVLA adapter calls reset() without explicit seed"
                if model == "smolvla" else
                "Adapter receives seed=42 and passes it to env.reset()"
            ),
            "control_mode": "absolute" if model == "xvla" else "relative",
            "initial_state": recorder.initial_state,
            "initial_state_vs_base": recorder.initial_diffs,
            "episode_call_seconds": elapsed,
            "reference_baseline_path": str(baseline_path),
            "reference_baseline_sha256": hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
            "limitations": (
                "Single episode; cannot infer significance or reasoning. "
                "CONTROL may alter attention; EXTRA combines state and affordance. "
                "Tokenizer truncation has not yet been verified."
            ),
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        recorder.save_json(result_path, metadata=metadata)
        print("ADAPTER_RETURN_TYPE:", type(adapter_return).__name__, flush=True)
        print("INITIAL_QPOS_MAX_DIFF:", recorder.initial_diffs["qpos_max_abs_diff"], flush=True)
        print("INITIAL_QVEL_MAX_DIFF:", recorder.initial_diffs["qvel_max_abs_diff"], flush=True)
        print("INPUT_SHA256:", metadata["supplied_instruction_sha256"], flush=True)
        print("RECORDED_STEPS:", summary["steps"], flush=True)
        print("RECORDED_SUCCESS:", summary["success"], flush=True)
        print("OBSERVED_SUCCESS_FIELD:", summary["success_observed"], flush=True)
        print("EXPLICIT_RESET_CALLS:", summary["explicit_reset_calls"], flush=True)
        print("EPISODE_CALL_SECONDS:", elapsed, flush=True)
        print("STEP20_PROMPT_PILOT_RECORD_OK", flush=True)
    finally:
        try:
            if recorder is not None:
                recorder.close()
            elif env is not None:
                env.close()
        except Exception as exc:
            print("CLOSE_WARNING:", repr(exc), file=sys.stderr, flush=True)


def summarize() -> None:
    config = load_conditions()
    expected_desc = catalog_description(CATALOG, SUITE, TASK_ID)
    for model in MODELS:
        base = baseline_record(BASE_DIR / f"{model}_base.json", model, expected_desc)
        for condition in ("base", *CONDITIONS):
            data = base if condition == "base" else json.loads(
                (OUTPUT_DIR / f"{model}_{condition}.json").read_text(encoding="utf-8")
            )
            metadata = data["metadata"]
            if metadata["model"] != model or metadata["condition"] != condition:
                raise RuntimeError(f"Wrong model/condition in {model}/{condition}")
            if condition != "base":
                prompt = prompt_for(expected_desc, config, condition)
                if metadata["supplied_task_description"] != prompt:
                    raise RuntimeError("Recorded prompt differs from fixed condition")
                if metadata["supplied_instruction_sha256"] != text_digest(prompt):
                    raise RuntimeError("Incorrect recorded prompt SHA256")
                compare_initial_states(base["metadata"]["initial_state"], metadata["initial_state"])
                validate_summary(data, MAX_STEPS)
            sec = metadata.get("episode_call_seconds")
            print(
                f"MODEL={model} CONDITION={condition} SUCCESS={data['success']} "
                f"STEPS={data['steps']} SECONDS={sec}"
            )
    print("STEP20_ALL_CONDITIONS_SUMMARY_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--condition", choices=CONDITIONS)
    args = parser.parse_args()
    if args.preflight:
        if args.model or args.condition:
            parser.error("--preflight does not accept --model/--condition")
        preflight()
    elif args.summarize:
        if args.model or args.condition:
            parser.error("--summarize does not accept --model/--condition")
        summarize()
    else:
        if args.model is None or args.condition is None:
            parser.error("--model and --condition are required for a model run")
        execute(args.model, args.condition)


if __name__ == "__main__":
    main()
