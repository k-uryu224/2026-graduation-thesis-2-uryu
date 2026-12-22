"""Recording bridge between Action Atlas adapters and EpisodeRecorder.

Step 34-3b. This module does not import Action Atlas, LeRobot, LIBERO,
torch, or numpy. It wraps an already-constructed adapter / policy / env
with temporary instance-level hooks, records what actually passes through
those calls into an EpisodeRecorder, and restores every hook afterwards,
including on exceptions. Existing adapter, policy, and environment code
is never modified.

Observed call forms (step 34-3a static audit v2, experiments/model_adapters.py):

- SmolVLA: ``adapter.prepare_batch(observation, task_desc)``;
  ``policy.select_action(batch)`` generates a chunk through
  ``policy._get_action_chunk`` only when its action queue is empty.
  ``env.step(action_7d)`` on a single LiberoEnv.
- pi0.5: ``adapter.prepare_batch(observation, task_desc, env)``;
  ``policy.select_action(batch)`` generates through
  ``policy.predict_action_chunk`` only when ``policy._action_queue`` is
  empty. ``env.step(action[None, :])`` on a vector env.
- X-VLA: ``adapter.prepare_batch(observation, task_desc, env)``;
  ``policy.select_action(batch)`` generates through
  ``policy._get_action_chunk`` only when its action queue is empty.
  Native actions may be wider than 7; the environment receives the
  post-processed 7-D action. ``env.step(action[None, :])`` on a vector env.

All three policies read language tokens from
``batch["observation.language.tokens"]`` (LeRobot OBS_LANGUAGE_TOKENS).
The bridge captures that tensor/list from the prepared batch when present.
Capture is evidence that tokens reached the prepared batch; it is not a
retention judgment, so retention is always recorded as ``unknown`` here.

Chunk reuse: a policy_call record is created only when a chunk-generating
method (``_get_action_chunk`` or ``predict_action_chunk``) actually runs
inside ``select_action``. Steps served from the action queue reference the
previous policy_call_id. ``prepare_batch`` runs on every step in the
existing adapters, but a batch prepared for a queue-served step is not the
input that generated the action, so it is not recorded as a policy call.

Terminal state: LeRobot's LiberoEnv.step calls ``self.reset()`` internally
when terminated, before returning. Reading simulator state after the outer
``env.step`` would therefore record the post-reset state as the terminal
state. To avoid that, the bridge also hooks the inner environment's step
(``env._env`` for a single LiberoEnv, ``env.envs[0]._env`` for a vector
env) and snapshots qpos/qvel immediately after the inner physics step,
before any outer reset. If no inner environment can be located and no
explicit ``state_after_provider`` is supplied, a terminated step cannot be
recorded honestly: the bridge raises RecordingBridgeError instead of
fabricating a terminal state. That step is then not recorded; this is a
documented limitation, not a silent fallback.

State capture: qpos/qvel are read from ``sim.data`` on the environment or
its inner environment, or from caller-supplied providers. If no state can
be located, the bridge raises rather than inventing values, because the
data contract requires real qpos/qvel for every step.
"""
from __future__ import annotations

import copy
import math
from typing import Any, Callable, Mapping, Optional, Sequence

from research.reasoning_transfer.recording.env_events import (
    capture_snapshot_from_env, unavailable_snapshot)
from research.reasoning_transfer.recording.episode_recorder import EpisodeRecorder

TOKEN_KEYS = ("observation.language.tokens", "language.tokens", "input_ids")
MASK_KEYS = ("observation.language.attention_mask", "language.attention_mask",
             "attention_mask")


class RecordingBridgeError(RuntimeError):
    """The bridge cannot record honestly; no value was fabricated."""


def _to_list(value: Any) -> Optional[list]:
    """Convert a tensor/array/list-like to a plain nested list, or None."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        try:
            value = value.cpu()
        except Exception:
            return None
    if hasattr(value, "numpy"):
        try:
            value = value.numpy()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            value = value.tolist()
        except Exception:
            return None
    if isinstance(value, (list, tuple)):
        return list(value)
    return None


def _flatten_numbers(value: Any) -> Optional[list[float]]:
    nested = _to_list(value)
    if nested is None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            nested = [value]
        else:
            return None
    flat: list[float] = []

    def walk(item: Any) -> bool:
        if isinstance(item, (list, tuple)):
            return all(walk(x) for x in item)
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return False
        if not math.isfinite(float(item)):
            return False
        flat.append(float(item))
        return True

    return flat if walk(nested) else None


def _first_row_ints(value: Any) -> Optional[list[int]]:
    nested = _to_list(value)
    if nested is None or not nested:
        return None
    row = nested[0] if isinstance(nested[0], (list, tuple)) else nested
    if not row:
        return None
    out = []
    for item in row:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        if int(item) != item or item < 0:
            return None
        out.append(int(item))
    return out


def _first_row_mask(value: Any) -> Optional[list[int]]:
    """Convert an attention mask row to 0/1 ints, or None if unavailable.

    LeRobot's tokenizer processor puts the mask in the batch as a bool
    tensor, so bool elements (Python, NumPy, or Torch, all of which become
    Python bools via ``tolist``) are valid here, unlike token IDs. Integer
    0/1 elements are also accepted. Anything else, including None, is
    treated as missing rather than estimated.
    """
    nested = _to_list(value)
    if nested is None or not nested:
        return None
    row = nested[0] if isinstance(nested[0], (list, tuple)) else nested
    if not row:
        return None
    out = []
    for item in row:
        if isinstance(item, bool):
            out.append(1 if item else 0)
        elif isinstance(item, int) and item in (0, 1):
            out.append(item)
        else:
            return None
    return out


def _unwrap_scalar(value: Any) -> tuple[bool, Any]:
    """Unwrap a scalar-like value without treating False/0.0 as missing.

    Returns (True, scalar) for a single value, including NumPy scalars and
    0-d / 1-element arrays or tensors. Returns (False, None) for None,
    empty or multi-element containers, and unconvertible values.
    """
    if value is None:
        return (False, None)
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            return (False, None)
        return _unwrap_scalar(value[0])
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        try:
            value = value.cpu()
        except Exception:
            pass
    if hasattr(value, "numpy"):
        try:
            value = value.numpy()
        except Exception:
            pass
    if hasattr(value, "tolist"):
        try:
            converted = value.tolist()
        except Exception:
            return (False, None)
        return _unwrap_scalar(converted)
    return (True, value)


def _scalar_bool(value: Any) -> Optional[bool]:
    ok, scalar = _unwrap_scalar(value)
    if not ok or scalar is None:
        return None
    if isinstance(scalar, bool):
        return scalar
    if isinstance(scalar, (int, float)):
        return bool(scalar)
    return None


def _scalar_float(value: Any) -> Optional[float]:
    ok, scalar = _unwrap_scalar(value)
    if not ok or scalar is None:
        return None
    if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
        return None
    result = float(scalar)
    return result if math.isfinite(result) else None


def _sim_state(obj: Any) -> Optional[tuple[list[float], list[float]]]:
    """Read (qpos, qvel) from obj.sim.data / obj.env.sim.data if present."""
    for candidate in (obj, getattr(obj, "env", None), getattr(obj, "unwrapped", None)):
        sim = getattr(candidate, "sim", None) if candidate is not None else None
        data = getattr(sim, "data", None) if sim is not None else None
        if data is None:
            continue
        qpos = _flatten_numbers(getattr(data, "qpos", None))
        qvel = _flatten_numbers(getattr(data, "qvel", None))
        if qpos and qvel:
            return qpos, qvel
    return None


def _inner_env(env: Any) -> Any:
    """Locate the inner (robosuite) env whose step precedes auto-reset."""
    envs = getattr(env, "envs", None)
    if envs:
        try:
            first = envs[0]
        except Exception:
            first = None
        if first is not None:
            inner = getattr(first, "_env", None)
            if inner is not None and inner is not env:
                return inner
    inner = getattr(env, "_env", None)
    if inner is not None and inner is not env:
        return inner
    return None


def _instance_dict(obj: Any) -> dict:
    """Return obj's instance __dict__, or {} if it has none."""
    try:
        return vars(obj)
    except TypeError:
        return {}


class _Hook:
    """One temporary instance-attribute replacement with exact restore.

    The attribute state is captured in ``install()``, immediately before
    the wrapper replaces it, so a value assigned to the instance after
    this hook object was constructed (for example a caller-installed
    ``env.reset`` wrapper) is the value restored afterwards:

    - if the instance had its own attribute, that exact value is put back;
    - if the attribute resolved through the class, only the temporary
      instance attribute is removed, restoring class resolution.

    ``restore()`` is idempotent and is a no-op if never installed.
    """

    def __init__(self, obj: Any, name: str, wrapper: Callable):
        self.obj = obj
        self.name = name
        self.wrapper = wrapper
        self.had_own = False
        self.own_value: Any = None
        self.original: Any = None
        self._installed = False

    def install(self) -> None:
        if self._installed:
            return
        own = _instance_dict(self.obj)
        self.had_own = self.name in own
        self.own_value = own.get(self.name)
        self.original = getattr(self.obj, self.name)
        setattr(self.obj, self.name, self.wrapper)
        self._installed = True

    def restore(self) -> None:
        if not self._installed:
            return
        # Mark first so a failing restore is not retried into a state the
        # caller no longer expects; the error still propagates.
        self._installed = False
        if self.had_own:
            setattr(self.obj, self.name, self.own_value)
        elif self.name in _instance_dict(self.obj):
            delattr(self.obj, self.name)


class RecordingBridge:
    """Wrap one adapter episode run and record it into an EpisodeRecorder.

    Exactly one of ``recorder`` / ``recorder_factory`` must be given.
    ``recorder_factory(initial_state)`` is called after the environment
    reset inside ``run_episode``, with ``{"qpos": [...], "qvel": [...]}``
    snapshotted post-reset, so the runner can build a trial whose initial
    state is the measured one. With a pre-built ``recorder``, the same
    snapshot is exposed as ``initial_state_snapshot`` and continuity with
    the trial is checked by the recorder at finalize time.

    ``token_limit`` / ``truncation_side`` are runner-supplied facts about
    the preprocessor configuration; the bridge does not infer them.
    ``information_ids`` must match the trial's information IDs; when a
    recorder is supplied they are read from its trial if not given.
    """

    def __init__(
        self,
        adapter: Any,
        recorder: Optional[EpisodeRecorder] = None,
        recorder_factory: Optional[Callable[[dict], EpisodeRecorder]] = None,
        *,
        information_ids: Optional[Sequence[str]] = None,
        token_limit: Optional[int] = None,
        truncation_side: str = "unknown",
        state_provider: Optional[Callable[[Any], Any]] = None,
        state_after_provider: Optional[Callable[[Any], Any]] = None,
        observation_refs_provider: Optional[Callable[[int, Any], list]] = None,
        capture_env_snapshots: bool = True,
    ):
        if (recorder is None) == (recorder_factory is None):
            raise RecordingBridgeError(
                "Give exactly one of recorder / recorder_factory")
        if truncation_side not in ("left", "right", "unknown"):
            raise RecordingBridgeError(f"Invalid truncation_side: {truncation_side!r}")
        self.adapter = adapter
        self._recorder = recorder
        self._recorder_factory = recorder_factory
        self._information_ids = list(information_ids) if information_ids is not None else None
        self._token_limit = token_limit
        self._truncation_side = truncation_side
        self._state_provider = state_provider
        self._state_after_provider = state_after_provider
        self._observation_refs_provider = observation_refs_provider
        self._capture_env_snapshots = capture_env_snapshots

        self.initial_state_snapshot: Optional[dict] = None
        self._hooks: list[_Hook] = []
        self._env: Any = None
        self._pending_batch: Any = None
        self._pending_observation: Any = None
        self._chunk_generated = False
        self._chunk_hook_installed = False
        self._current_call_id: Optional[str] = None
        self._call_counter = 0
        self._pending_native_action: Optional[list[float]] = None
        self._inner_snapshot: Optional[tuple[list[float], list[float]]] = None
        self._in_outer_step = False
        self._in_reset = False
        self._settling_in_current_reset = 0
        self._last_reset_settling_steps: Optional[int] = None
        self._inner_env_snapshot: Optional[dict] = None
        self.initial_env_snapshot: Optional[dict] = None
        self.settling_steps_excluded_total = 0
        self.autoreset_count = 0
        self.autoreset_settling_steps: Optional[int] = None

    @property
    def recorder(self) -> Optional[EpisodeRecorder]:
        return self._recorder

    # -- state helpers -------------------------------------------------
    def _capture_state(self, env: Any) -> tuple[list[float], list[float]]:
        if self._state_provider is not None:
            state = self._state_provider(env)
            qpos = _flatten_numbers(state[0]) if state else None
            qvel = _flatten_numbers(state[1]) if state else None
            if qpos and qvel:
                return qpos, qvel
            raise RecordingBridgeError("state_provider returned no usable qpos/qvel")
        for candidate in (env, _inner_env(env)):
            if candidate is None:
                continue
            state = _sim_state(candidate)
            if state is not None:
                return state
        raise RecordingBridgeError(
            "Cannot locate simulator qpos/qvel (sim.data) on env or inner env; "
            "supply state_provider. No state was fabricated.")

    def _state_record(self, index: int, state: tuple[list[float], list[float]],
                      env_snapshot: Optional[dict] = None) -> dict:
        record = {
            "state_index": index,
            "qpos": list(state[0]),
            "qvel": list(state[1]),
            "robot_state_ref": None,
            "scene_state_ref": None,
            "contact_ref": None,
        }
        if self._capture_env_snapshots and env_snapshot is not None:
            record["env_snapshot"] = copy.deepcopy(env_snapshot)
        return record

    def _capture_env_snapshot(self, env: Any, phase: str,
                              observation: Any = None,
                              excluded_settling_steps: Optional[int] = None
                              ) -> Optional[dict]:
        if not self._capture_env_snapshots:
            return None
        return capture_snapshot_from_env(env, phase, observation,
                                         excluded_settling_steps)

    def _info_ids(self) -> list[str]:
        if self._information_ids is not None:
            return list(self._information_ids)
        trial = getattr(self._recorder, "_trial", None)
        if isinstance(trial, Mapping):
            return [x["info_id"] for x in trial.get("information", [])]
        return []

    # -- hook wrappers -------------------------------------------------
    def _wrap_prepare_batch(self, original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            batch = original(*args, **kwargs)
            self._pending_observation = args[0] if args else kwargs.get("observation")
            self._pending_batch = batch
            return batch
        return wrapper

    def _wrap_chunk(self, original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            self._chunk_generated = True
            return result
        return wrapper

    def _wrap_select_action(self, original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            self._chunk_generated = False
            action = original(*args, **kwargs)
            native = _flatten_numbers(action)
            if native is None:
                raise RecordingBridgeError(
                    "policy.select_action returned a non-numeric action; "
                    "native action cannot be recorded")
            self._pending_native_action = native
            if self._chunk_generated or not self._chunk_hook_installed:
                self._record_policy_call(
                    new_chunk=True if self._chunk_hook_installed else None)
            elif self._current_call_id is None:
                raise RecordingBridgeError(
                    "Action served from chunk queue before any chunk was "
                    "generated under this bridge; policy call is unknown")
            return action
        return wrapper

    def _record_policy_call(self, new_chunk: Optional[bool]) -> None:
        recorder = self._recorder
        if recorder is None:
            raise RecordingBridgeError(
                "Policy call before recorder creation (env.reset not seen)")
        batch = self._pending_batch
        input_ids = None
        attention_mask = None
        if isinstance(batch, Mapping):
            for key in TOKEN_KEYS:
                if key in batch:
                    input_ids = _first_row_ints(batch[key])
                    if input_ids is not None:
                        break
            if input_ids is not None:
                for key in MASK_KEYS:
                    if key in batch:
                        mask = _first_row_mask(batch[key])
                        if mask is not None:
                            if len(mask) != len(input_ids):
                                raise RecordingBridgeError(
                                    "attention_mask length "
                                    f"{len(mask)} does not match input_ids "
                                    f"length {len(input_ids)}; refusing to "
                                    "record a mismatched mask")
                            attention_mask = mask
                        break
        actual = input_ids is not None
        self._call_counter += 1
        call_id = f"call-{self._call_counter}"
        recorder.record_policy_call({
            "run_id": recorder.run_id,
            "policy_call_id": call_id,
            "step": recorder.step_count + 1,
            "rendered_text": None,
            "input_ids": input_ids if actual else None,
            "attention_mask": attention_mask if actual else None,
            "token_limit": self._token_limit,
            "truncation_side": self._truncation_side,
            "original_instruction_retention": "unknown",
            "original_instruction_evidence": None,
            "information_retention": [
                {"info_id": info_id, "status": "unknown", "evidence": None}
                for info_id in self._info_ids()
            ],
            "capture_status": "actual" if actual else "unavailable",
            "new_action_chunk": new_chunk,
        })
        self._current_call_id = call_id
        self._pending_batch = None

    def _wrap_reset(self, original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Dummy-action settling steps inside reset() reach the inner
            # step hook while _in_reset is set; they are counted and
            # excluded from snapshots/event detection.  The state after
            # reset completes is the initial state.
            self._in_reset = True
            self._settling_in_current_reset = 0
            try:
                result = original(*args, **kwargs)
            finally:
                self._in_reset = False
            settling = self._settling_in_current_reset
            if self._in_outer_step:
                # Auto-reset inside env.step (e.g. LiberoEnv on terminated):
                # the pre-reset terminal snapshot was already captured at
                # the inner step and must not be overwritten by settling.
                self.autoreset_count += 1
                self.autoreset_settling_steps = settling
                return result
            self._last_reset_settling_steps = settling
            qpos, qvel = self._capture_state(self._env)
            self.initial_state_snapshot = {"qpos": qpos, "qvel": qvel}
            observation = result[0] if isinstance(result, tuple) and result else result
            self.initial_env_snapshot = self._capture_env_snapshot(
                self._env, "initial", observation, settling)
            if self._recorder is None and self._recorder_factory is not None:
                self._recorder = self._recorder_factory(
                    copy.deepcopy(self.initial_state_snapshot))
            return result
        return wrapper

    def _wrap_inner_step(self, original: Callable, inner: Any) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result = original(*args, **kwargs)
            if self._in_reset:
                # Reset settling step: excluded from the event series and
                # never overwrites the pre-auto-reset terminal snapshot.
                self._settling_in_current_reset += 1
                self.settling_steps_excluded_total += 1
                return result
            if self._in_outer_step:
                state = _sim_state(inner)
                if state is not None:
                    self._inner_snapshot = state
                observation = (result[0] if isinstance(result, tuple)
                               and result else result)
                self._inner_env_snapshot = self._capture_env_snapshot(
                    inner, "step", observation)
            return result
        return wrapper

    def _wrap_env_step(self, original: Callable) -> Callable:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            recorder = self._recorder
            if recorder is None:
                raise RecordingBridgeError(
                    "env.step before recorder creation (env.reset not seen)")
            if self._current_call_id is None or self._pending_native_action is None:
                raise RecordingBridgeError(
                    "env.step without a preceding recorded policy call")
            env_action = _flatten_numbers(args[0] if args else kwargs.get("action"))
            if env_action is None or len(env_action) != 7:
                raise RecordingBridgeError(
                    "Environment action is not a numeric 7-D vector; "
                    "refusing to step unrecorded")
            step_number = recorder.step_count + 1
            state_before = self._capture_state(self._env)
            if step_number == 1 and self.initial_env_snapshot is not None:
                snapshot_before = self.initial_env_snapshot
            else:
                snapshot_before = self._capture_env_snapshot(
                    self._env,
                    "initial" if step_number == 1 else "step",
                    excluded_settling_steps=(
                        self._last_reset_settling_steps
                        if step_number == 1 else None))
            self._inner_snapshot = None
            self._inner_env_snapshot = None
            self._in_outer_step = True
            try:
                result = original(*args, **kwargs)
            finally:
                self._in_outer_step = False
            observation, reward, terminated, truncated, info = result
            terminated_b = _scalar_bool(terminated)
            truncated_b = _scalar_bool(truncated)
            if terminated_b is None or truncated_b is None:
                raise RecordingBridgeError(
                    "env.step returned non-boolean terminated/truncated")
            if self._state_after_provider is not None:
                raw = self._state_after_provider(self._env)
                qpos = _flatten_numbers(raw[0]) if raw else None
                qvel = _flatten_numbers(raw[1]) if raw else None
                if not qpos or not qvel:
                    raise RecordingBridgeError(
                        "state_after_provider returned no usable qpos/qvel")
                state_after = (qpos, qvel)
            elif self._inner_snapshot is not None:
                state_after = self._inner_snapshot
            elif terminated_b:
                raise RecordingBridgeError(
                    "Terminated step but no inner-env step snapshot: the "
                    "outer env may auto-reset before returning, so the "
                    "pre-reset terminal qpos/qvel cannot be captured. "
                    "Step not recorded; supply state_after_provider or an "
                    "env with a locatable inner env.")
            else:
                state_after = self._capture_state(self._env)
            success = None
            if isinstance(info, Mapping) and "is_success" in info:
                success = _scalar_bool(info["is_success"])
            if self._inner_env_snapshot is not None:
                snapshot_after = copy.deepcopy(self._inner_env_snapshot)
                if terminated_b:
                    snapshot_after["phase"] = "terminal_pre_reset"
            elif terminated_b:
                # No inner snapshot: a fresh capture would be the
                # post-auto-reset state, so record unavailable honestly.
                snapshot_after = (
                    unavailable_snapshot(
                        "terminal_pre_reset",
                        "no inner-step snapshot before auto-reset")
                    if self._capture_env_snapshots else None)
            else:
                snapshot_after = self._capture_env_snapshot(self._env, "step")
            refs: list = []
            if self._observation_refs_provider is not None:
                refs = self._observation_refs_provider(
                    step_number, self._pending_observation) or []
            recorder.record_step({
                "run_id": recorder.run_id,
                "step": step_number,
                "policy_call_id": self._current_call_id,
                "observation_refs": refs,
                "state_before": self._state_record(
                    step_number - 1, state_before, snapshot_before),
                "state_after": self._state_record(
                    step_number, state_after, snapshot_after),
                "native_action": list(self._pending_native_action),
                "environment_action_7d": env_action,
                "reward": _scalar_float(reward),
                "terminated": terminated_b,
                "truncated": truncated_b,
                "environment_success": success,
            })
            self._pending_native_action = None
            self._pending_observation = None
            return result
        return wrapper

    # -- installation --------------------------------------------------
    def _install(self, env: Any) -> None:
        self._env = env
        policy = getattr(self.adapter, "policy", None)
        if policy is None:
            raise RecordingBridgeError("adapter.policy is None; load the model first")
        hooks: list[_Hook] = []

        def add(obj: Any, name: str, wrapper: Callable) -> None:
            if not hasattr(obj, name):
                raise RecordingBridgeError(f"{type(obj).__name__} has no {name}")
            hooks.append(_Hook(obj, name, wrapper))

        add(self.adapter, "prepare_batch",
            self._wrap_prepare_batch(getattr(self.adapter, "prepare_batch")))
        # Wrap every chunk-generating method present: SmolVLA/X-VLA generate
        # via _get_action_chunk inside select_action, pi0.5 via
        # predict_action_chunk. The flag is boolean, so nested calls
        # (predict -> _get) still count as one generation.
        for candidate in ("_get_action_chunk", "predict_action_chunk"):
            if hasattr(policy, candidate):
                add(policy, candidate,
                    self._wrap_chunk(getattr(policy, candidate)))
                self._chunk_hook_installed = True
        add(policy, "select_action",
            self._wrap_select_action(getattr(policy, "select_action")))
        add(env, "reset", self._wrap_reset(getattr(env, "reset")))
        inner = _inner_env(env)
        if inner is not None and hasattr(inner, "step"):
            add(inner, "step", self._wrap_inner_step(getattr(inner, "step"), inner))
        add(env, "step", self._wrap_env_step(getattr(env, "step")))
        self._hooks = hooks
        try:
            for hook in hooks:
                hook.install()
        except BaseException:
            # Never leave a partially installed hook set behind.
            self._restore()
            raise

    def _restore(self) -> None:
        hooks, self._hooks = self._hooks, []
        self._chunk_hook_installed = False
        self._in_outer_step = False
        self._in_reset = False
        first_error: Optional[BaseException] = None
        for hook in reversed(hooks):
            try:
                hook.restore()
            except BaseException as exc:  # keep restoring the rest
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def run_episode(self, env: Any, task_desc: str, **kwargs: Any) -> Any:
        """Run adapter.run_episode under hooks; return its result unchanged.

        Exceptions from the adapter/policy/env propagate unchanged and all
        hooks are restored. The recorder is not finalized here; the runner
        decides when to finalize (an incomplete episode will fail recorder
        validation rather than being reported as a completed failure).
        """
        self._install(env)
        try:
            return self.adapter.run_episode(env, task_desc, **kwargs)
        finally:
            self._restore()
