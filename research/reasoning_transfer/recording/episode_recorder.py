"""In-memory episode recorder with schema validation and no-overwrite JSON output.

Receives already captured records. It does not load a VLA, step an environment,
infer information retention, or decide whether behavior used information.
"""
from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Mapping

from research.reasoning_transfer.validation import ValidationError, validate, validate_episode


class EpisodeRecorder:
    """Collect one episode's records, validate them, and optionally save atomically.

    API order: record_call(s) and record_step(s) in the run loop, then finalize().
    Calls may be reused across several environment steps for chunked policies.
    """

    def __init__(self, trial: Mapping[str, Any]):
        validate("trial", trial)
        self._trial = copy.deepcopy(dict(trial))
        self._calls: list[dict[str, Any]] = []
        self._steps: list[dict[str, Any]] = []
        self._call_ids: set[str] = set()
        self._finalized = False
        self._bundle: dict[str, Any] | None = None

    @property
    def run_id(self) -> str:
        return self._trial["run_id"]

    @property
    def step_count(self) -> int:
        return len(self._steps)

    def _ensure_open(self) -> None:
        if self._finalized:
            raise ValidationError("Recorder is finalized")

    def record_policy_call(self, record: Mapping[str, Any]) -> None:
        self._ensure_open()
        item = copy.deepcopy(dict(record))
        validate("policy_call", item)
        if item["run_id"] != self.run_id:
            raise ValidationError("Policy call run_id mismatch")
        call_id = item["policy_call_id"]
        if call_id in self._call_ids:
            raise ValidationError(f"Duplicate policy_call_id: {call_id}")
        known_info = {x["info_id"] for x in self._trial["information"]}
        record_info = {x["info_id"] for x in item["information_retention"]}
        if record_info != known_info:
            raise ValidationError("Policy call information IDs differ from trial")
        self._call_ids.add(call_id)
        self._calls.append(item)

    def record_step(self, record: Mapping[str, Any]) -> None:
        self._ensure_open()
        item = copy.deepcopy(dict(record))
        validate("step", item)
        if item["run_id"] != self.run_id:
            raise ValidationError("Step run_id mismatch")
        expected = len(self._steps) + 1
        if item["step"] != expected:
            raise ValidationError(f"Expected step {expected}, received {item['step']}")
        if item["policy_call_id"] not in self._call_ids:
            raise ValidationError("Step references an unrecorded policy call")
        self._steps.append(item)

    def preview(self) -> dict[str, Any]:
        """Return a deep-copied bundle after cross-record validation."""
        self._ensure_open()
        if not self._steps:
            raise ValidationError("Cannot finalize an episode with no environment steps")
        outcome = {
            "run_id": self.run_id,
            "status": "completed",
            "steps": len(self._steps),
            "environment_success": self._steps[-1]["environment_success"],
            "stop_reason": self._stop_reason(self._steps[-1], self._trial["max_steps"]),
            "terminal_state_before_reset": True if self._steps[-1]["terminated"] else None,
            "error_message": None,
        }
        calls = copy.deepcopy(self._calls)
        steps = copy.deepcopy(self._steps)
        validate_episode(self._trial, calls, steps, outcome)
        return {"trial": copy.deepcopy(self._trial), "calls": calls,
                "steps": steps, "outcome": outcome}

    @staticmethod
    def _stop_reason(last_step: Mapping[str, Any], max_steps: int) -> str:
        if last_step["terminated"]:
            return "terminated"
        if last_step["truncated"]:
            return "truncated"
        if last_step["step"] == max_steps:
            return "max_steps"
        raise ValidationError("Last step has no terminal flag and max_steps not reached")

    def finalize(self, output_dir: str | os.PathLike[str] | None = None) -> dict[str, Any]:
        """Validate and freeze the bundle; save one JSON file without overwrite if requested."""
        self._ensure_open()
        bundle = self.preview()
        if output_dir is not None:
            self._write_exclusive(Path(output_dir), bundle)
        self._bundle = copy.deepcopy(bundle)
        self._finalized = True
        return copy.deepcopy(bundle)

    def _write_exclusive(self, directory: Path, bundle: Mapping[str, Any]) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        if directory.is_symlink() or not directory.is_dir():
            raise ValidationError("Output directory must be a real directory")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", self.run_id):
            raise ValidationError("Unsafe run_id for output filename")
        target = directory / f"{self.run_id}.json"
        payload = (json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        temporary_name: str | None = None
        try:
            fd, temporary_name = tempfile.mkstemp(prefix=".episode-", suffix=".tmp", dir=directory)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            try:
                # Atomic hard-link publication fails if the target already exists.
                os.link(temporary_name, target)
            except FileExistsError as exc:
                raise FileExistsError(f"Refusing to overwrite existing episode: {target}") from exc
            return target
        finally:
            if temporary_name is not None:
                try:
                    os.unlink(temporary_name)
                except FileNotFoundError:
                    pass

    def saved_bundle(self) -> dict[str, Any]:
        if not self._finalized or self._bundle is None:
            raise ValidationError("Recorder is not finalized")
        return copy.deepcopy(self._bundle)
