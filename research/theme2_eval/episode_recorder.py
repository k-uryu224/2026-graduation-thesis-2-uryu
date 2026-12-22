"""Record the commands sent to a single LIBERO environment.

The recorder is a thin wrapper: it does not load models, create environments,
modify the incoming action, or change the result returned by ``env.step``.
"""

import json
from pathlib import Path

import numpy as np


def _single_bool(value):
    """Convert a scalar or one-element array to bool; preserve missing data."""
    if value is None:
        return None
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"Expected one boolean value, got shape {array.shape}")
    return bool(array.item())


class EpisodeRecorder:
    """Record one episode for a single environment (or a size-one vector env)."""

    def __init__(self, env):
        self.env = env
        self.records = []
        self.reset_count = 0

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        result = self.env.reset(*args, **kwargs)
        self.records = []
        self.reset_count += 1
        return result

    def step(self, action):
        action_copy = np.asarray(action).reshape(-1).copy()
        if action_copy.size != 7:
            raise ValueError(
                f"Expected a 7-D action sent to LIBERO, got {action_copy.size} elements"
            )

        # Forward the original action unchanged, including its original shape.
        result = self.env.step(action)
        if not isinstance(result, tuple) or len(result) != 5:
            raise ValueError("Expected env.step() to return a Gymnasium 5-tuple")

        _, _, terminated, truncated, info = result
        success = _single_bool(info.get("is_success")) if isinstance(info, dict) else None
        self.records.append(
            {
                "step": len(self.records),
                "environment_action_7d": action_copy.astype(float).tolist(),
                "is_success": success,
                "terminated": _single_bool(terminated),
                "truncated": _single_bool(truncated),
            }
        )
        return result

    def summary(self, metadata=None):
        known_successes = [
            item["is_success"] for item in self.records if item["is_success"] is not None
        ]
        return {
            "schema_version": 1,
            "metadata": dict(metadata or {}),
            "success": any(known_successes) if known_successes else None,
            "success_observed": bool(known_successes),
            "steps": len(self.records),
            "explicit_reset_calls": self.reset_count,
            "action_type": "environment_step_input_7d",
            "trajectory": list(self.records),
        }

    def save_json(self, path, metadata=None):
        """Save without overwriting an existing file."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x", encoding="utf-8") as output:
            json.dump(self.summary(metadata), output, indent=2, ensure_ascii=False)

    def close(self):
        return self.env.close()
