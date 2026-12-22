"""Compare two saved episodes with identical prompts/seeds; never modify data."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def compare(first: dict, second: dict, atol: float = 1e-6) -> dict:
    a = first.get("metadata", {})
    b = second.get("metadata", {})
    keys = ("model", "condition", "suite", "task_id", "max_steps", "policy_seed",
            "environment_reset_seed", "supplied_instruction_sha256", "condition_config_sha256")
    for key in keys:
        if a.get(key) is None or a.get(key) != b.get(key):
            raise ValueError(f"Metadata mismatch on {key}")
    if a.get("replicate") == b.get("replicate"):
        raise ValueError("Require distinct replicate identifiers")
    initial_diff = {}
    for key in ("qpos", "qvel"):
        x = np.asarray(a["initial_state"][key], dtype=float)
        y = np.asarray(b["initial_state"][key], dtype=float)
        if x.shape != y.shape or x.ndim != 1 or x.size == 0:
            raise ValueError(f"Invalid initial {key} shapes")
        initial_diff[key] = float(np.max(np.abs(x-y)))
    actions = []
    for record in (first, second):
        trace = record["trajectory"]
        if len(trace) != record["steps"]:
            raise ValueError("Trajectory length mismatch")
        arr = np.asarray([row["environment_action_7d"] for row in trace], dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 7 or not np.all(np.isfinite(arr)):
            raise ValueError("Invalid environment actions")
        actions.append(arr)
    x, y = actions
    upto = min(len(x), len(y))
    abs_diff = np.max(np.abs(x[:upto]-y[:upto]),axis=1) if upto else np.array([])
    different = np.flatnonzero(abs_diff > atol)
    same_length = len(x) == len(y)
    same_actions = same_length and different.size == 0
    same_success = first.get("success") == second.get("success")
    return {
        "initial_max_abs_diff": initial_diff,
        "steps": [len(x),len(y)],
        "success": [first.get("success"), second.get("success")],
        "first_action_difference_step": int(different[0]) if different.size else None,
        "maximum_common_prefix_action_difference": float(np.max(abs_diff)) if upto else None,
        "actions_match_within_tolerance": bool(same_actions),
        "outcome_matches": bool(same_success),
        "reproducibility_observed_at_tolerance": bool(same_actions and same_success and
            all(v <= atol for v in initial_diff.values())),
        "tolerance": atol,
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", type=Path, required=True)
    parser.add_argument("--second", type=Path, required=True)
    parser.add_argument("--atol", type=float, default=1e-6)
    args=parser.parse_args()
    if args.atol < 0:
        parser.error("--atol must be non-negative")
    report=compare(json.loads(args.first.read_text(encoding="utf-8")),
                   json.loads(args.second.read_text(encoding="utf-8")),args.atol)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("STEP25_REPEAT_COMPARISON_COMPLETE")

if __name__ == "__main__":
    main()
