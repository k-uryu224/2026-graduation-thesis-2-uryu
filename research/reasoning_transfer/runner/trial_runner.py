"""Generic single-trial runner for reasoning-transfer recording (step 34-4).

The runner consumes one already-specified trial manifest and, in execute
mode, runs exactly that one trial through the Action Atlas recording
bridge into an EpisodeRecorder. It does not design tasks, prompts, or
conditions, does not generate combinations of conditions, and does not
judge information utilization.

Manifest format (JSON object, unknown keys are rejected)::

    {
      "manifest_version": "1.0",
      "trial": {
        ... every field of the step 34-1 trial record, except that
        "initial_state" is only {"index": <int>} ...
      },
      "output_dir": "<directory for the episode JSON>",
      "execution": {                      // optional
        "device": "cuda:0",
        "resolution": 256,
        "token_limit": null,
        "truncation_side": "unknown",
        "atlas_root": "~/vla-instruction-transfer-deps/action-atlas"
      }
    }

The manifest deliberately carries no initial qpos/qvel: those are
measured from the environment after reset and inserted by the recorder
factory, so a recorded initial state is always the observed one. For
manifest validation only, the trial template is checked with the
existing trial validator using placeholder qpos/qvel values that are
discarded immediately and never written anywhere.

Dry-run validates the manifest form, required values, and output-path
collision only. It imports no model or environment code and creates no
files or directories. Model/environment imports happen lazily inside
the default adapter factory, which is called only in execute mode.

Errors are never rewritten as success or failure: if the adapter, the
bridge, or the recorder raises, the exception propagates and no episode
JSON is created. Input tokens or attention masks that cannot be
captured stay unavailable/null exactly as the bridge records them; the
runner never fills in estimated values.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from research.reasoning_transfer.adapters.action_atlas_recording import (
    RecordingBridge,
)
from research.reasoning_transfer.recording.episode_recorder import (
    EpisodeRecorder,
)
from research.reasoning_transfer.validation import validate, validate_episode

MANIFEST_VERSION = "1.0"

_TRIAL_FIELDS = {
    "schema_version", "classification_version", "run_id", "model",
    "checkpoint", "checkpoint_revision", "adapter_revision",
    "environment_revision", "suite", "task_id", "condition_id", "pair_id",
    "policy_seed", "environment_seed", "max_steps", "initial_state",
    "control_mode", "original_instruction", "supplied_instruction",
    "supplied_instruction_sha256", "information", "environment_metadata",
}

_EXECUTION_DEFAULTS = {
    "device": "cuda:0",
    "resolution": 256,
    "token_limit": None,
    "truncation_side": "unknown",
    "atlas_root": "~/vla-instruction-transfer-deps/action-atlas",
}


class TrialRunnerError(RuntimeError):
    """The manifest or the run cannot proceed honestly; nothing was faked."""


@dataclass(frozen=True)
class TrialPlan:
    """A validated manifest, ready for dry-run reporting or execution."""

    manifest: dict
    trial_template: dict
    execution: dict
    output_dir: Path
    episode_path: Path

    @property
    def run_id(self) -> str:
        return self.trial_template["run_id"]

    def summary(self, mode: str) -> dict:
        return {
            "mode": mode,
            "run_id": self.run_id,
            "model": self.trial_template["model"],
            "suite": self.trial_template["suite"],
            "task_id": self.trial_template["task_id"],
            "condition_id": self.trial_template["condition_id"],
            "max_steps": self.trial_template["max_steps"],
            "policy_seed": self.trial_template["policy_seed"],
            "environment_seed": self.trial_template["environment_seed"],
            "initial_state_index": self.trial_template["initial_state"]["index"],
            "output_dir": str(self.output_dir),
            "episode_path": str(self.episode_path),
        }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise TrialRunnerError(message)


def _validate_execution(raw: Any) -> dict:
    if raw is None:
        raw = {}
    _require(isinstance(raw, Mapping), "manifest.execution must be an object")
    unknown = set(raw) - set(_EXECUTION_DEFAULTS)
    _require(not unknown, f"manifest.execution has unknown keys: {sorted(unknown)}")
    execution = dict(_EXECUTION_DEFAULTS)
    execution.update(raw)
    _require(isinstance(execution["device"], str) and execution["device"],
             "execution.device must be a non-empty string")
    _require(type(execution["resolution"]) is int and execution["resolution"] > 0,
             "execution.resolution must be a positive integer")
    token_limit = execution["token_limit"]
    _require(token_limit is None or (type(token_limit) is int and token_limit > 0),
             "execution.token_limit must be null or a positive integer")
    _require(execution["truncation_side"] in ("left", "right", "unknown"),
             "execution.truncation_side must be left, right, or unknown")
    atlas_root = execution["atlas_root"]
    _require(atlas_root is None or (isinstance(atlas_root, str) and atlas_root),
             "execution.atlas_root must be null or a non-empty string")
    return execution


def _validate_trial_template(raw: Any) -> dict:
    _require(isinstance(raw, Mapping), "manifest.trial must be an object")
    _require(set(raw) == _TRIAL_FIELDS,
             "manifest.trial must carry exactly the trial fields; "
             f"missing={sorted(_TRIAL_FIELDS - set(raw))} "
             f"unknown={sorted(set(raw) - _TRIAL_FIELDS)}")
    template = copy.deepcopy(dict(raw))
    initial = template["initial_state"]
    _require(isinstance(initial, Mapping) and set(initial) == {"index"},
             "manifest.trial.initial_state must be exactly {\"index\": <int>}; "
             "qpos/qvel are measured after reset, not supplied in advance")
    _require(type(initial["index"]) is int and initial["index"] >= 0,
             "manifest.trial.initial_state.index must be a non-negative integer")
    # Reuse the step 34-1 trial validator for every other field. The
    # placeholder qpos/qvel exist only for this check, are discarded
    # with the candidate, and are never recorded or written.
    candidate = copy.deepcopy(template)
    candidate["initial_state"] = {
        "index": initial["index"], "qpos": [0.0], "qvel": [0.0]}
    validate("trial", candidate)
    return template


def _check_output_collision(output_dir: Path, episode_path: Path) -> None:
    if episode_path.exists() or episode_path.is_symlink():
        raise FileExistsError(f"Refusing to overwrite existing episode: {episode_path}")
    # The recorder creates output_dir at finalize time; dry-run must not.
    # Only verify that an existing ancestor would not block that.
    for ancestor in (output_dir, *output_dir.parents):
        if ancestor.exists() or ancestor.is_symlink():
            _require(ancestor.is_dir() and not ancestor.is_symlink(),
                     f"Output path ancestor is not a real directory: {ancestor}")
            break


def validate_manifest(manifest: Any, base_dir: Optional[Path] = None) -> TrialPlan:
    """Validate one manifest and return its plan. No side effects."""
    _require(isinstance(manifest, Mapping),
             "manifest must be a single JSON object describing one trial; "
             "lists or condition combinations are not accepted")
    _require(set(manifest) <= {"manifest_version", "trial", "output_dir", "execution"},
             f"manifest has unknown keys: "
             f"{sorted(set(manifest) - {'manifest_version', 'trial', 'output_dir', 'execution'})}")
    _require(manifest.get("manifest_version") == MANIFEST_VERSION,
             f"manifest.manifest_version must be {MANIFEST_VERSION!r}")
    _require("trial" in manifest, "manifest.trial is required")
    _require("output_dir" in manifest, "manifest.output_dir is required")
    template = _validate_trial_template(manifest["trial"])
    execution = _validate_execution(manifest.get("execution"))
    raw_output = manifest["output_dir"]
    _require(isinstance(raw_output, str) and raw_output,
             "manifest.output_dir must be a non-empty string")
    output_dir = Path(raw_output).expanduser()
    if not output_dir.is_absolute():
        output_dir = (Path(base_dir) if base_dir is not None else Path.cwd()) / output_dir
    episode_path = output_dir / f"{template['run_id']}.json"
    _check_output_collision(output_dir, episode_path)
    return TrialPlan(
        manifest=copy.deepcopy(dict(manifest)),
        trial_template=template,
        execution=execution,
        output_dir=output_dir,
        episode_path=episode_path,
    )


def load_manifest(path: str | Path) -> tuple[dict, Path]:
    """Read a manifest JSON file; return (manifest, its directory)."""
    manifest_path = Path(path)
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    return data, manifest_path.resolve().parent


def dry_run(manifest: Any, base_dir: Optional[Path] = None) -> dict:
    """Validate form, required values, and output collision only.

    Imports no model/environment code and creates no files.
    """
    return validate_manifest(manifest, base_dir=base_dir).summary("dry-run")


def _default_adapter_factory(atlas_root: Optional[str]) -> Callable[[str], Any]:
    def factory(model: str) -> Any:
        # Lazy import: Action Atlas / LeRobot / LIBERO are touched only
        # when a trial is actually executed, never during dry-run.
        if atlas_root is not None:
            root = str(Path(atlas_root).expanduser())
            if root not in sys.path:
                sys.path.insert(0, root)
        from experiments.model_adapters import get_adapter

        return get_adapter(model)

    return factory


def _default_seeder(seed: int) -> None:
    """Seed policy RNGs. Raises if numpy/torch are unavailable.

    Silently skipping a missing RNG would misrecord the seed as applied,
    so absence is an explicit error in execute mode.
    """
    random.seed(seed)
    import numpy as np
    import torch

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _locate_init_state_id(env: Any) -> int:
    candidates = []
    envs = getattr(env, "envs", None)
    if envs:
        candidates.append(envs[0])
    candidates.append(env)
    for candidate in candidates:
        for obj in (candidate, getattr(candidate, "unwrapped", None)):
            if obj is not None and hasattr(obj, "init_state_id"):
                return int(obj.init_state_id)
    raise TrialRunnerError(
        "Cannot locate init_state_id on env; refusing to guess the "
        "initial-state index")


def run_trial(
    manifest: Any,
    base_dir: Optional[Path] = None,
    adapter_factory: Optional[Callable[[str], Any]] = None,
    seeder: Optional[Callable[[int], None]] = None,
) -> dict:
    """Execute exactly the one trial in the manifest and save its episode.

    The episode JSON is written exclusively (never overwritten) by the
    recorder after the episode completes and validates. Any error
    propagates unchanged and leaves no episode JSON behind.
    """
    plan = validate_manifest(manifest, base_dir=base_dir)
    template = plan.trial_template
    execution = plan.execution
    if adapter_factory is None:
        adapter_factory = _default_adapter_factory(execution["atlas_root"])
    if seeder is None:
        seeder = _default_seeder

    adapter = adapter_factory(template["model"])
    adapter.load_model(device=execution["device"])
    env, actual_instruction, _ = adapter.create_env(
        template["task_id"],
        suite=template["suite"],
        resolution=execution["resolution"],
        max_steps=template["max_steps"],
    )
    if actual_instruction != template["original_instruction"]:
        raise TrialRunnerError(
            "Adapter instruction differs from manifest original_instruction: "
            f"adapter={actual_instruction!r} "
            f"manifest={template['original_instruction']!r}")

    environment_seed = template["environment_seed"]
    policy_seed = template["policy_seed"]
    seeded_reset_calls = 0

    # Enforce the environment seed even when an adapter calls reset()
    # without one, then re-seed policy RNGs after reset (same method as
    # the step 34-3c smoke driver). The wrapper is removed afterwards,
    # restoring the env's original reset attribute state exactly.
    original_reset = env.reset
    reset_had_own = "reset" in vars(env)
    reset_own_value = vars(env).get("reset")

    def seeded_reset(*args: Any, **kwargs: Any) -> Any:
        nonlocal seeded_reset_calls
        if args:
            raise TrialRunnerError("Unsupported positional reset arguments")
        if kwargs.get("seed") is not None and int(kwargs["seed"]) != environment_seed:
            raise TrialRunnerError("Adapter reset seed differs from manifest environment_seed")
        kwargs["seed"] = environment_seed
        result = original_reset(**kwargs)
        seeder(policy_seed)
        seeded_reset_calls += 1
        return result

    env.reset = seeded_reset

    def recorder_factory(initial_state: dict) -> EpisodeRecorder:
        init_index = _locate_init_state_id(env)
        if init_index != template["initial_state"]["index"]:
            raise TrialRunnerError(
                f"Env init_state_id {init_index} differs from manifest "
                f"initial_state.index {template['initial_state']['index']}")
        trial = copy.deepcopy(template)
        trial["initial_state"] = {
            "index": init_index,
            "qpos": list(initial_state["qpos"]),
            "qvel": list(initial_state["qvel"]),
        }
        return EpisodeRecorder(trial)

    bridge = RecordingBridge(
        adapter,
        recorder_factory=recorder_factory,
        information_ids=[x["info_id"] for x in template["information"]],
        token_limit=execution["token_limit"],
        truncation_side=execution["truncation_side"],
    )
    try:
        seeder(policy_seed)
        bridge.run_episode(
            env,
            template["supplied_instruction"],
            max_steps=template["max_steps"],
            seed=environment_seed,
        )
    finally:
        if reset_had_own:
            env.reset = reset_own_value
        elif "reset" in vars(env):
            delattr(env, "reset")

    if seeded_reset_calls < 1:
        raise TrialRunnerError("Seeded reset wrapper was never called")
    recorder = bridge.recorder
    if recorder is None:
        raise TrialRunnerError("Bridge recorder was not created (reset not seen)")

    # finalize validates the completed episode before writing, and the
    # write itself is exclusive: an incomplete or invalid episode
    # produces no JSON rather than a partial record.
    bundle = recorder.finalize(plan.output_dir)

    saved = json.loads(plan.episode_path.read_text(encoding="utf-8"))
    validate_episode(saved["trial"], saved["calls"], saved["steps"], saved["outcome"])
    if saved["trial"]["run_id"] != plan.run_id:
        raise TrialRunnerError("Saved episode run_id differs from manifest")

    summary = plan.summary("execute")
    summary.update({
        "steps": bundle["outcome"]["steps"],
        "environment_success": bundle["outcome"]["environment_success"],
        "stop_reason": bundle["outcome"]["stop_reason"],
        "policy_call_count": len(bundle["calls"]),
        "token_capture_statuses": [c["capture_status"] for c in bundle["calls"]],
        "attention_mask_recorded_calls": sum(
            1 for c in bundle["calls"] if c["attention_mask"] is not None),
        "seeded_reset_calls": seeded_reset_calls,
        "episode_sha256": hashlib.sha256(
            plan.episode_path.read_bytes()).hexdigest(),
    })
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run or dry-run exactly one reasoning-transfer trial manifest")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="validate manifest and output collision only; "
                             "no model/environment import, no files created")
    args = parser.parse_args(argv)
    manifest, base_dir = load_manifest(args.manifest)
    if args.dry_run:
        result = dry_run(manifest, base_dir=base_dir)
    else:
        result = run_trial(manifest, base_dir=base_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
