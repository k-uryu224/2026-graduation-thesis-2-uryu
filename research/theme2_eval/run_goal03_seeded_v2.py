"""Run ONE seed-controlled Goal03 episode with audited v2 prompts.

Requires existing Step11/20/24 modules and reference results. Never edits
Action Atlas or past results. One independent process is used per invocation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

from audit_goal03_prompt_v2 import load_v2_config, make_condition_prompts
from run_candidate_baseline import CHECKPOINTS, catalog_description, validate_summary
from run_goal03_prompt_pilot import GuardedRecorder, baseline_record

SUITE = "libero_goal"
TASK_ID = 3
MAX_STEPS = 280
MODELS = ("smolvla", "pi05", "xvla")
CONDITIONS = ("base", "control", "extra")
CONFIG = Path(__file__).with_name("goal03_conditions_v2.json")
CATALOG = Path("results/theme2_eval/task_inventory/libero_catalog_v1.json")
BASE_DIR = Path("results/theme2_eval/candidate_baseline/libero_goal_task03")
TOKEN_REPORT = Path("results/theme2_eval/token_audit/goal03_v2.json")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def seed_everything(seed: int) -> None:
    """Seed the available RNGs; does not promise bitwise GPU determinism."""
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SeededGuardedRecorder(GuardedRecorder):
    """Apply env seed even when the adapter calls reset() with no seed.

    Re-seed policy RNG *after* the environment reset so that incidental
    random draws in reset do not affect the initial policy noise stream.
    """

    def __init__(self, env, reference_initial: dict, env_seed: int, policy_seed: int):
        super().__init__(env, reference_initial)
        self.env_seed = int(env_seed)
        self.policy_seed = int(policy_seed)
        self.seeded_reset_calls = 0

    def reset(self, *args, **kwargs):
        if args:
            raise ValueError("Unsupported positional reset arguments; stop rather than guess")
        if "seed" in kwargs and kwargs["seed"] is not None:
            if int(kwargs["seed"]) != self.env_seed:
                raise ValueError("Adapter reset seed differs from required environment seed")
        kwargs["seed"] = self.env_seed
        result = super().reset(**kwargs)
        seed_everything(self.policy_seed)
        self.seeded_reset_calls += 1
        return result


def preflight(model: str, condition: str, config_path: Path = CONFIG,
              report_path: Path = TOKEN_REPORT, catalog_path: Path = CATALOG,
              baseline_dir: Path = BASE_DIR) -> dict:
    """Check immutable prompt, tokenizer audit, BASE reference. No VLA load."""
    config_bytes = config_path.read_bytes()
    config = load_v2_config(config_path)
    base_text = catalog_description(catalog_path, SUITE, TASK_ID)
    base = baseline_record(baseline_dir / f"{model}_base.json", model, base_text)
    prompt = make_condition_prompts(base_text, config)[condition]
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_config_sha = hashlib.sha256(config_bytes).hexdigest()
    if report.get("config_sha256") != expected_config_sha:
        raise ValueError("Step24 audit does not match the current v2 condition file")
    rec = report["models"][model]["conditions"][condition]
    if rec.get("final_prompt_sha256") != digest(prompt) or rec.get("final_prompt") != prompt:
        raise ValueError("Prompt differs from Step24 token audit")
    if rec.get("truncated") is not False or rec.get("full_token_count", 999999) > rec.get("max_length", 0):
        raise ValueError("Prompt is not certified to fit input token length")
    if rec.get("retained_token_count") != rec.get("full_token_count"):
        raise ValueError("Tokenizer audit retained count differs from full count")
    return {
        "base": base,
        "base_path": baseline_dir / f"{model}_base.json",
        "config": config,
        "config_sha256": expected_config_sha,
        "token_report_sha256": hashlib.sha256(report_path.read_bytes()).hexdigest(),
        "prompt": prompt,
        "prompt_sha256": digest(prompt),
        "token_count": rec["full_token_count"],
        "token_limit": rec["max_length"],
    }


def run(model: str, condition: str, policy_seed: int, env_seed: int,
        replicate: int, result_path: Path) -> None:
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite: {result_path}")
    info = preflight(model, condition)
    atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas_root.is_dir():
        raise FileNotFoundError(f"Action Atlas not found: {atlas_root}")

    sys.path.insert(0, str(atlas_root))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter(model)
    env = None
    recorder = None
    try:
        adapter.load_model(device="cuda:0")
        env, actual_desc, _ = adapter.create_env(
            TASK_ID, suite=SUITE, resolution=256, max_steps=MAX_STEPS
        )
        if actual_desc != info["base"]["metadata"]["task_description"]:
            raise ValueError("Adapter and catalog task texts differ")
        recorder = SeededGuardedRecorder(
            env, info["base"]["metadata"]["initial_state"], env_seed, policy_seed
        )
        # Ensures a defined RNG state also before policy.reset().
        seed_everything(policy_seed)
        started = time.perf_counter()
        adapter.run_episode(recorder, info["prompt"], max_steps=MAX_STEPS, seed=env_seed)
        elapsed = round(time.perf_counter() - started, 4)
        summary = recorder.summary()
        validate_summary(summary, MAX_STEPS)
        if recorder.seeded_reset_calls != 1 or recorder.initial_diffs is None:
            raise RuntimeError("Expected exactly one verified, seeded explicit reset")

        metadata = {
            "experiment_type": "goal03_seeded_short_prompt_v2",
            "model": model,
            "checkpoint": CHECKPOINTS[model],
            "suite": SUITE,
            "task_id": TASK_ID,
            "task_order_index": 0,
            "condition": condition,
            "task_description": actual_desc,
            "additional_information": None if condition == "base"
                else info["config"]["conditions"][condition]["text"],
            "supplied_task_description": info["prompt"],
            "supplied_instruction_sha256": info["prompt_sha256"],
            "condition_config_sha256": info["config_sha256"],
            "token_audit_sha256": info["token_report_sha256"],
            "audited_token_count": info["token_count"],
            "audited_token_limit": info["token_limit"],
            "pi05_token_audit_is_approximate": model == "pi05",
            "policy_seed": policy_seed,
            "environment_reset_seed": env_seed,
            "replicate": replicate,
            "seed_method": "random.seed, numpy.random.seed, torch.manual_seed, "
                "torch.cuda.manual_seed_all; applied after explicit env.reset",
            "determinism_guaranteed": False,
            "max_steps": MAX_STEPS,
            "resolution": 256,
            "control_mode": "absolute" if model == "xvla" else "relative",
            "initial_state": recorder.initial_state,
            "initial_state_vs_base": recorder.initial_diffs,
            "reference_baseline_path": str(info["base_path"]),
            "reference_baseline_sha256": hashlib.sha256(info["base_path"].read_bytes()).hexdigest(),
            "episode_call_seconds": elapsed,
            "interpretation": "Feasibility/reproducibility check only; not independent evidence of reasoning utilization",
        }
        result_path.parent.mkdir(parents=True, exist_ok=True)
        recorder.save_json(result_path, metadata=metadata)
        print("MODEL:", model, flush=True)
        print("CONDITION:", condition, flush=True)
        print("POLICY_SEED:", policy_seed, flush=True)
        print("ENV_SEED:", env_seed, flush=True)
        print("REPLICATE:", replicate, flush=True)
        print("INITIAL_QPOS_MAX_DIFF:", recorder.initial_diffs["qpos_max_abs_diff"], flush=True)
        print("INITIAL_QVEL_MAX_DIFF:", recorder.initial_diffs["qvel_max_abs_diff"], flush=True)
        print("RECORDED_STEPS:", summary["steps"], flush=True)
        print("RECORDED_SUCCESS:", summary["success"], flush=True)
        print("EPISODE_CALL_SECONDS:", elapsed, flush=True)
        print("RESULT:", result_path, flush=True)
        print("STEP25_SEEDED_EPISODE_COMPLETE", flush=True)
    finally:
        try:
            if recorder is not None:
                recorder.close()
            elif env is not None:
                env.close()
        except Exception as exc:
            print("CLOSE_WARNING:", repr(exc), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--policy-seed", type=int, default=42)
    parser.add_argument("--env-seed", type=int, default=42)
    parser.add_argument("--replicate", type=int, default=1)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.policy_seed <= 2**32 - 1) or not (0 <= args.env_seed <= 2**32 - 1):
        parser.error("Seeds must be integers in [0, 2**32-1]")
    if args.replicate < 1:
        parser.error("Replicate must be positive")
    if not args.preflight and args.result is None:
        parser.error("--result is required except for --preflight")
    info = preflight(args.model, args.condition)
    print("PROMPT_SHA256:", info["prompt_sha256"])
    print("PROMPT_TOKENS:", f"{info['token_count']}/{info['token_limit']}")
    if args.preflight:
        print("STEP25_PREFLIGHT_OK")
    else:
        run(args.model, args.condition, args.policy_seed, args.env_seed,
            args.replicate, args.result)


if __name__ == "__main__":
    main()
