"""Environment-step snapshots and model-independent event detection.

A snapshot is captured from the LIBERO BDDL task environment (the object
reached as ``env._env.env`` for a single LiberoEnv and as
``env.envs[0]._env.env`` for a vector env) at environment-step granularity,
never at policy-call granularity.  The same snapshot format is produced for
SmolVLA, pi0.5 and X-VLA, so one event detector can be applied to all three
from common environment state only.  The detector never reads native model
actions or policy calls.

Values that cannot be obtained are recorded as ``None`` with an explicit
``unavailable`` / ``partial`` status and an error note.  Nothing is guessed:
a missing EEF position, gripper state or contact result stays missing and
makes the affected event ``unevaluable`` rather than ``not_detected``.

Reset settling steps (the dummy-action steps inside ``LiberoEnv.reset``) are
not snapshots.  The bridge counts and excludes them; the reset-completed
state is the ``initial`` snapshot.  The terminal snapshot is captured at the
inner physics step, before any automatic reset, and is labelled
``terminal_pre_reset``.

Event thresholds are not decided here.  ``EventParams`` must be supplied in
full by the caller, is frozen, and carries a SHA-256 fingerprint so the exact
parameter set fixed before looking at results can be recorded and checked.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

SNAPSHOT_SCHEMA_VERSION = "env_snapshot/1"
PHASES = ("initial", "step", "terminal_pre_reset")


def _numbers(value: Any) -> Optional[list[float]]:
    """Flatten a numeric scalar/vector (list, tuple, numpy-like) to floats."""
    if value is None or isinstance(value, bool):
        return None
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        try:
            value = tolist()
        except Exception:
            return None
    if isinstance(value, (int, float)):
        return [float(value)] if math.isfinite(float(value)) else None
    if isinstance(value, (list, tuple)):
        out: list[float] = []
        for item in value:
            flat = _numbers(item)
            if flat is None:
                return None
            out.extend(flat)
        return out
    return None


def _vec3(value: Any) -> Optional[list[float]]:
    flat = _numbers(value)
    if flat is None:
        return None
    # Batched observations arrive as [[x, y, z]]; _numbers flattens them.
    if len(flat) == 3:
        return flat
    if len(flat) > 3 and len(flat) % 3 == 0:
        return flat[:3]
    return None


def _bool_or_none(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    flat = _numbers(value)
    if flat is not None and len(flat) == 1 and flat[0] in (0.0, 1.0):
        return bool(flat[0])
    return None


def _call_or_value(obj: Any, name: str) -> tuple[bool, Any, Optional[str]]:
    """Return (present, value, error) for an attribute or zero-arg method."""
    if obj is None or not hasattr(obj, name):
        return False, None, None
    try:
        value = getattr(obj, name)
        if callable(value):
            value = value()
        return True, value, None
    except Exception as exc:  # API present but failed: record, do not guess.
        return True, None, f"{name}: {type(exc).__name__}: {exc}"


def _attr_path(obj: Any, path: str) -> Any:
    current = obj
    for part in path.split("."):
        if current is None:
            return None
        if isinstance(current, Mapping):
            current = current.get(part)
        elif isinstance(current, (list, tuple)) and part.isdigit():
            index = int(part)
            current = current[index] if index < len(current) else None
        else:
            current = getattr(current, part, None)
    return current


def locate_bddl_env(env: Any) -> Any:
    """Locate the BDDL task environment from any of the three model forms.

    SmolVLA: ``env._env.env``.  pi0.5 / X-VLA: ``env.envs[0]._env.env``.
    The inner robosuite env itself (``inner.env``) and a bare BDDL env are
    also accepted so the bridge can capture at the inner step.  Returns
    ``None`` when no candidate exposes the BDDL object dictionaries.
    """
    candidates: list[Any] = []
    envs = getattr(env, "envs", None)
    if envs:
        try:
            first = envs[0]
        except Exception:
            first = None
        if first is not None:
            candidates.append(_attr_path(first, "_env.env"))
            candidates.append(_attr_path(first, "env"))
    candidates.append(_attr_path(env, "_env.env"))
    candidates.append(_attr_path(env, "env"))
    candidates.append(env)
    for candidate in candidates:
        if candidate is None:
            continue
        if hasattr(candidate, "objects_dict") or hasattr(
            candidate, "object_states_dict"
        ):
            return candidate
    return None


def _entity_state(bddl: Any, name: str, kind: str) -> Any:
    states = getattr(bddl, "object_states_dict", None)
    if isinstance(states, Mapping) and name in states:
        return states[name]
    for attr in ("objects_dict", "fixtures_dict", "object_sites_dict"):
        table = getattr(bddl, attr, None)
        if isinstance(table, Mapping) and name in table:
            return table[name]
    return None


def _capture_entity(bddl: Any, name: str, kind: str) -> dict:
    errors: list[str] = []
    position: Optional[list[float]] = None
    orientation_kind: Optional[str] = None
    orientation: Optional[list[float]] = None
    joint_state: Optional[list[float]] = None
    is_open: Optional[bool] = None
    is_close: Optional[bool] = None
    state = _entity_state(bddl, name, kind)
    if state is None:
        errors.append("no object state found in BDDL dictionaries")
    else:
        present, geom, error = _call_or_value(state, "get_geom_state")
        if error:
            errors.append(error)
        if present and isinstance(geom, Mapping):
            for key in ("body_xpos", "site_xpos", "xpos", "pos", "position"):
                position = _vec3(geom.get(key))
                if position is not None:
                    break
            quat = _numbers(geom.get("body_xquat"))
            if quat is None:
                quat = _numbers(geom.get("quat"))
            if quat is not None and len(quat) == 4:
                orientation_kind, orientation = "quaternion", quat
            else:
                xmat = _numbers(geom.get("site_xmat"))
                if xmat is None:
                    xmat = _numbers(geom.get("xmat"))
                if xmat is not None and len(xmat) == 9:
                    orientation_kind, orientation = "rotation_matrix", xmat
        if position is None:
            for method in ("get_site_xpos", "get_xpos", "get_pos"):
                present, value, error = _call_or_value(state, method)
                if error:
                    errors.append(error)
                if present:
                    position = _vec3(value)
                    if position is not None:
                        break
        if orientation is None:
            present, value, error = _call_or_value(state, "get_site_xmat")
            if error:
                errors.append(error)
            xmat = _numbers(value) if present else None
            if xmat is not None and len(xmat) == 9:
                orientation_kind, orientation = "rotation_matrix", xmat
        present, value, error = ((False, None, None) if kind != "fixture"
                             else _call_or_value(state, "get_joint_state"))
        if error:
            errors.append(error)
        if present:
            if isinstance(value, Mapping):
                joint_state = _numbers([value[k] for k in sorted(value)])
            else:
                joint_state = _numbers(value)
        for field in (("is_open", "is_close") if kind == "fixture" else ()) :
            present, value, error = _call_or_value(state, field)
            if error:
                errors.append(error)
            if present:
                parsed = _bool_or_none(value)
                if field == "is_open":
                    is_open = parsed
                else:
                    is_close = parsed
    if position is None and state is None:
        status = "unavailable"
    elif position is None:
        status = "partial"
        errors.append("position unavailable")
    else:
        status = "ok"
    return {
        "id": name,
        "kind": kind,
        "position": position,
        "orientation_kind": orientation_kind,
        "orientation": orientation,
        "joint_state": joint_state,
        "is_open": is_open,
        "is_close": is_close,
        "status": status,
        "errors": errors,
    }


def _robot(bddl: Any) -> Any:
    robots = getattr(bddl, "robots", None)
    if robots:
        try:
            return robots[0]
        except Exception:
            return None
    return getattr(bddl, "robot", None)


def _capture_eef(bddl: Any, observation: Any) -> dict:
    errors: list[str] = []
    robot = _robot(bddl)
    candidates = [
        ("observation.robot0_eef_pos", _attr_path(observation, "robot0_eef_pos")),
        ("bddl.robot0_eef_pos", getattr(bddl, "robot0_eef_pos", None)),
        ("robot.robot_state.eef.pos", _attr_path(robot, "robot_state.eef.pos")),
        ("robot.eef_pos", getattr(robot, "eef_pos", None)),
        ("robot.controller.ee_pos", _attr_path(robot, "controller.ee_pos")),
        ("robot.ee_pos", getattr(robot, "ee_pos", None)),
    ]
    for source, value in candidates:
        if callable(value):
            try:
                value = value()
            except Exception as exc:
                errors.append(f"{source}: {type(exc).__name__}: {exc}")
                continue
        position = _vec3(value)
        if position is not None:
            return {"position": position, "source": source,
                    "status": "ok", "errors": errors}
    errors.append("no EEF position candidate produced a 3-vector")
    return {"position": None, "source": None,
            "status": "unavailable", "errors": errors}


def _capture_gripper(bddl: Any, observation: Any) -> dict:
    errors: list[str] = []
    robot = _robot(bddl)
    gripper = getattr(robot, "gripper", None)
    candidates = [
        ("observation.robot0_gripper_qpos",
         _attr_path(observation, "robot0_gripper_qpos")),
        ("robot.gripper_qpos", getattr(robot, "gripper_qpos", None)),
        ("robot.robot_state.gripper.qpos",
         _attr_path(robot, "robot_state.gripper.qpos")),
        ("gripper.qpos", getattr(gripper, "qpos", None)),
    ]
    for source, value in candidates:
        if callable(value):
            try:
                value = value()
            except Exception as exc:
                errors.append(f"{source}: {type(exc).__name__}: {exc}")
                continue
        qpos = _numbers(value)
        if qpos:
            return {"qpos": qpos, "source": source,
                    "status": "ok", "errors": errors}
    present, value, error = _call_or_value(gripper, "get_qpos")
    if error:
        errors.append(error)
    qpos = _numbers(value) if present else None
    if qpos:
        return {"qpos": qpos, "source": "gripper.get_qpos",
                "status": "ok", "errors": errors}
    # robosuite-style: index sim qpos by the gripper joint indexes.
    sim = getattr(bddl, "sim", None)
    data = getattr(sim, "data", None)
    full_qpos = _numbers(getattr(data, "qpos", None))
    for source, indexes in (
        ("sim.qpos[gripper.joint_indexes]",
         getattr(gripper, "joint_indexes", None)),
        ("sim.qpos[robot.gripper_joint_indexes]",
         getattr(robot, "gripper_joint_indexes", None)),
    ):
        idx = _numbers(indexes)
        if full_qpos and idx:
            picked = [full_qpos[int(i)] for i in idx
                      if 0 <= int(i) < len(full_qpos)]
            if picked and len(picked) == len(idx):
                return {"qpos": picked, "source": source,
                        "status": "ok", "errors": errors}
    joints = getattr(gripper, "joints", None)
    get_joint_qpos = getattr(data, "get_joint_qpos", None)
    if joints and callable(get_joint_qpos):
        try:
            picked = []
            for joint in joints:
                flat = _numbers(get_joint_qpos(joint))
                if not flat:
                    picked = []
                    break
                picked.extend(flat)
            if picked:
                return {"qpos": picked, "source": "sim.get_joint_qpos",
                        "status": "ok", "errors": errors}
        except Exception as exc:
            errors.append(f"sim.get_joint_qpos: {type(exc).__name__}: {exc}")
    errors.append("no gripper qpos candidate produced values")
    return {"qpos": None, "source": None,
            "status": "unavailable", "errors": errors}


def _object_arg(bddl: Any, name: str) -> Any:
    get_object = getattr(bddl, "get_object", None)
    if callable(get_object):
        try:
            return get_object(name)
        except Exception:
            pass
    for attr in ("objects_dict", "fixtures_dict", "object_sites_dict"):
        table = getattr(bddl, attr, None)
        if isinstance(table, Mapping) and name in table:
            return table[name]
    return None


def _relation_call(bddl: Any, a_name: str, a_kind: str,
                   b_name: str, b_kind: str, method: str) -> tuple[Optional[bool], Optional[str]]:
    """Try state-level then env-level relation APIs; never guess."""
    errors: list[str] = []
    a_state = _entity_state(bddl, a_name, a_kind)
    b_state = _entity_state(bddl, b_name, b_kind)
    fn = getattr(a_state, method, None) if a_state is not None else None
    if callable(fn) and b_state is not None:
        try:
            parsed = _bool_or_none(fn(b_state))
            if parsed is not None:
                return parsed, None
            errors.append(f"state.{method} returned non-boolean")
        except Exception as exc:
            errors.append(f"state.{method}: {type(exc).__name__}: {exc}")
    fn = getattr(bddl, method, None)
    if callable(fn):
        a_arg = _object_arg(bddl, a_name)
        b_arg = _object_arg(bddl, b_name)
        if a_arg is not None and b_arg is not None:
            try:
                parsed = _bool_or_none(fn(a_arg, b_arg))
                if parsed is not None:
                    return parsed, None
                errors.append(f"env.{method} returned non-boolean")
            except Exception as exc:
                errors.append(f"env.{method}: {type(exc).__name__}: {exc}")
    if not errors:
        errors.append(f"{method} API not found")
    return None, "; ".join(errors)


def _capture_contacts(bddl: Any, objects: list[str], fixtures: list[str],
                      sites: list[str]) -> list[dict]:
    contacts: list[dict] = []
    robot = _robot(bddl)
    gripper = getattr(robot, "gripper", None)
    for name in objects:
        # Direct gripper-object check: env.check_contact(gripper, object).
        value: Optional[bool] = None
        error: Optional[str] = None
        fn = getattr(bddl, "check_contact", None)
        obj = _object_arg(bddl, name)
        if callable(fn) and gripper is not None and obj is not None:
            try:
                value = _bool_or_none(fn(gripper, obj))
                if value is None:
                    error = "env.check_contact(gripper, object) non-boolean"
            except Exception as exc:
                error = (f"env.check_contact(gripper, object): "
                         f"{type(exc).__name__}: {exc}")
        else:
            error = "env.check_contact / gripper / object not available"
        contacts.append({"a": "gripper", "b": name,
                         "kind": "gripper_object", "contact": value,
                         "status": "ok" if value is not None else "unavailable",
                         "error": error})
    pairs: list[tuple[str, str, str, str, str]] = []
    for i, a in enumerate(objects):
        for b in objects[i + 1:]:
            pairs.append((a, "object", b, "object", "object_object"))
    for a in objects:
        for b in fixtures:
            pairs.append((a, "object", b, "fixture", "object_fixture"))
    for a, a_kind, b, b_kind, kind in pairs:
        value, error = _relation_call(bddl, a, a_kind, b, b_kind,
                                      "check_contact")
        contacts.append({"a": a, "b": b, "kind": kind, "contact": value,
                         "status": "ok" if value is not None else "unavailable",
                         "error": error})
    return contacts


def _capture_relations(bddl: Any, objects: list[str], fixtures: list[str],
                       sites: list[str]) -> list[dict]:
    relations: list[dict] = []
    for a in objects:
        for b, b_kind in [(x, "fixture") for x in fixtures] + [
                (x, "site") for x in sites]:
            contain, contain_error = _relation_call(
                bddl, b, b_kind, a, "object", "check_contain")
            ontop, ontop_error = _relation_call(
                bddl, b, b_kind, a, "object", "check_ontop")
            errors = [e for e in (contain_error, ontop_error) if e]
            if contain is not None and ontop is not None:
                status = "ok"
            elif contain is None and ontop is None:
                status = "unavailable"
            else:
                status = "partial"
            relations.append({"a": a, "b": b, "contain": contain,
                              "ontop": ontop, "status": status,
                              "error": "; ".join(errors) or None})
    return relations


def unavailable_snapshot(phase: str, reason: str,
                         excluded_settling_steps: Optional[int] = None) -> dict:
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "phase": phase,
        "capture_status": "unavailable",
        "excluded_settling_steps": excluded_settling_steps,
        "objects_of_interest": None,
        "entities": [],
        "eef": {"position": None, "source": None,
                "status": "unavailable", "errors": [reason]},
        "gripper": {"qpos": None, "source": None,
                    "status": "unavailable", "errors": [reason]},
        "contacts": [],
        "relations": [],
    }


def capture_env_snapshot(bddl: Any, phase: str, observation: Any = None,
                         excluded_settling_steps: Optional[int] = None) -> dict:
    """Capture one environment-step snapshot; individual failures are data."""
    if phase not in PHASES:
        raise ValueError(f"Invalid snapshot phase: {phase!r}")
    if bddl is None:
        return unavailable_snapshot(phase, "BDDL environment not located",
                                    excluded_settling_steps)
    def names(attr: str) -> list[str]:
        table = getattr(bddl, attr, None)
        if isinstance(table, Mapping):
            return sorted(str(k) for k in table.keys())
        return []
    objects = names("objects_dict")
    fixtures = names("fixtures_dict")
    sites = names("object_sites_dict")
    if not objects and not fixtures and not sites:
        states = getattr(bddl, "object_states_dict", None)
        if isinstance(states, Mapping):
            objects = sorted(str(k) for k in states.keys())
    entities = ([_capture_entity(bddl, n, "object") for n in objects]
                + [_capture_entity(bddl, n, "fixture") for n in fixtures]
                + [_capture_entity(bddl, n, "site") for n in sites])
    interest = getattr(bddl, "obj_of_interest", None)
    if isinstance(interest, (list, tuple)):
        objects_of_interest: Optional[list[str]] = [str(x) for x in interest]
    elif isinstance(interest, str):
        objects_of_interest = [interest]
    else:
        objects_of_interest = None
    eef = _capture_eef(bddl, observation)
    gripper = _capture_gripper(bddl, observation)
    contacts = _capture_contacts(bddl, objects, fixtures, sites)
    relations = _capture_relations(bddl, objects, fixtures, sites)
    ok = (bool(entities)
          and all(e["status"] == "ok" for e in entities)
          and eef["status"] == "ok" and gripper["status"] == "ok"
          and all(c["status"] == "ok" for c in contacts))
    any_data = (any(e["position"] is not None for e in entities)
                or eef["position"] is not None or gripper["qpos"] is not None)
    capture_status = "ok" if ok else ("partial" if any_data else "unavailable")
    return {
        "schema_version": SNAPSHOT_SCHEMA_VERSION,
        "phase": phase,
        "capture_status": capture_status,
        "excluded_settling_steps": excluded_settling_steps,
        "objects_of_interest": objects_of_interest,
        "entities": entities,
        "eef": eef,
        "gripper": gripper,
        "contacts": contacts,
        "relations": relations,
    }


def capture_snapshot_from_env(env: Any, phase: str, observation: Any = None,
                              excluded_settling_steps: Optional[int] = None) -> dict:
    """Capture from an outer/inner env; never raises for capture failures."""
    try:
        return capture_env_snapshot(locate_bddl_env(env), phase, observation,
                                    excluded_settling_steps)
    except Exception as exc:
        return unavailable_snapshot(
            phase, f"capture failed: {type(exc).__name__}: {exc}",
            excluded_settling_steps)


@dataclass(frozen=True)
class EventParams:
    """Pre-fixed event thresholds.  No defaults: fix before seeing results."""

    target_object_id: str
    placement_target_id: Optional[str]
    approach_distance_m: float
    approach_ambiguous_margin_m: float
    gripper_closed_qpos_max: float
    gripper_ambiguous_margin: float
    grasp_window_steps: int
    lift_height_m: float
    lift_ambiguous_margin_m: float
    contact_required_for_grasp: bool

    def __post_init__(self) -> None:
        if not isinstance(self.target_object_id, str) or not self.target_object_id:
            raise ValueError("target_object_id must be a non-empty string")
        if self.placement_target_id is not None and (
                not isinstance(self.placement_target_id, str)
                or not self.placement_target_id):
            raise ValueError("placement_target_id must be None or non-empty")
        for name in ("approach_distance_m", "lift_height_m"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a positive finite number")
        for name in ("approach_ambiguous_margin_m", "gripper_closed_qpos_max",
                     "gripper_ambiguous_margin", "lift_ambiguous_margin_m"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative finite number")
        if not isinstance(self.grasp_window_steps, int) \
                or isinstance(self.grasp_window_steps, bool) \
                or self.grasp_window_steps < 0:
            raise ValueError("grasp_window_steps must be a non-negative int")
        if not isinstance(self.contact_required_for_grasp, bool):
            raise ValueError("contact_required_for_grasp must be bool")

    def to_dict(self) -> dict:
        return {
            "target_object_id": self.target_object_id,
            "placement_target_id": self.placement_target_id,
            "approach_distance_m": float(self.approach_distance_m),
            "approach_ambiguous_margin_m": float(self.approach_ambiguous_margin_m),
            "gripper_closed_qpos_max": float(self.gripper_closed_qpos_max),
            "gripper_ambiguous_margin": float(self.gripper_ambiguous_margin),
            "grasp_window_steps": int(self.grasp_window_steps),
            "lift_height_m": float(self.lift_height_m),
            "lift_ambiguous_margin_m": float(self.lift_ambiguous_margin_m),
            "contact_required_for_grasp": bool(self.contact_required_for_grasp),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "EventParams":
        expected = set(cls.__dataclass_fields__)
        if set(raw.keys()) != expected:
            raise ValueError(
                f"EventParams keys must be exactly {sorted(expected)}, "
                f"got {sorted(raw.keys())}")
        return cls(**dict(raw))

    @property
    def sha256(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True,
                               separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def extract_snapshot_series(steps: Sequence[Mapping[str, Any]]) -> list[dict]:
    """Build the state-indexed snapshot series from recorded step records.

    Entry 0 is step 1's ``state_before`` (the reset-completed initial state);
    entry ``k`` is step ``k``'s ``state_after``.  Old records without
    ``env_snapshot`` yield ``snapshot=None`` entries, which the detector
    reports as unevaluable instead of inventing state.
    """
    series: list[dict] = []
    if not steps:
        return series
    first_before = steps[0].get("state_before") or {}
    series.append({"state_index": int(first_before.get("state_index", 0)),
                   "snapshot": first_before.get("env_snapshot")})
    for step in steps:
        after = step.get("state_after") or {}
        series.append({"state_index": int(after.get("state_index",
                                                     len(series))),
                       "snapshot": after.get("env_snapshot")})
    return series


def _entity_position(snapshot: Optional[Mapping[str, Any]],
                     entity_id: str) -> Optional[list[float]]:
    if not snapshot:
        return None
    for entity in snapshot.get("entities", []):
        if entity.get("id") == entity_id:
            return _vec3(entity.get("position"))
    return None


def _eef_position(snapshot: Optional[Mapping[str, Any]]) -> Optional[list[float]]:
    if not snapshot:
        return None
    return _vec3((snapshot.get("eef") or {}).get("position"))


def _gripper_max_abs_qpos(snapshot: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not snapshot:
        return None
    qpos = _numbers((snapshot.get("gripper") or {}).get("qpos"))
    if not qpos:
        return None
    return max(abs(v) for v in qpos)


def _contact_value(snapshot: Optional[Mapping[str, Any]], a: str, b: str,
                   kind: str) -> Optional[bool]:
    if not snapshot:
        return None
    for contact in snapshot.get("contacts", []):
        if contact.get("a") == a and contact.get("b") == b \
                and contact.get("kind") == kind:
            return _bool_or_none(contact.get("contact"))
    return None


def _relation_value(snapshot: Optional[Mapping[str, Any]], a: str,
                    b: str) -> Optional[bool]:
    """True if contain or ontop is true; False only if both are known false."""
    if not snapshot:
        return None
    for relation in snapshot.get("relations", []):
        if relation.get("a") == a and relation.get("b") == b:
            contain = _bool_or_none(relation.get("contain"))
            ontop = _bool_or_none(relation.get("ontop"))
            if contain or ontop:
                return True
            if contain is False and ontop is False:
                return False
            return None
    return None


def _event(name: str, status: str, state_index: Optional[int] = None,
           evidence: Optional[dict] = None, reason: Optional[str] = None) -> dict:
    return {"event": name, "status": status, "state_index": state_index,
            "evidence": evidence or {}, "reason": reason}


def _onset(values: list[tuple[int, Optional[bool]]]) -> tuple[str, Optional[int]]:
    """Classify the first True in a boolean series with possible gaps."""
    seen_unknown = False
    for index, value in values:
        if value is True:
            if index == values[0][0] or seen_unknown:
                return "ambiguous", index
            return "detected", index
        if value is None:
            seen_unknown = True
    if seen_unknown or not values:
        return "unevaluable", None
    return "not_detected", None


def detect_events(series: Sequence[Mapping[str, Any]],
                  params: EventParams) -> dict:
    """Apply one fixed event rule to a common environment-state series.

    ``series`` is the output of :func:`extract_snapshot_series` (or an
    equivalent list of ``{"state_index", "snapshot"}``).  The rule uses only
    environment state: EEF/object distance, gripper-object contact, gripper
    qpos, object height and contain/ontop relations.  It does not read model
    native actions, policy calls, or model identity.
    """
    entries = sorted(series, key=lambda e: int(e["state_index"]))
    indexes = [int(e["state_index"]) for e in entries]
    snapshots = {int(e["state_index"]): e.get("snapshot") for e in entries}
    target = params.target_object_id
    events: list[dict] = []

    # -- approach: EEF within approach_distance_m of the target --------
    distances: list[tuple[int, Optional[float]]] = []
    for index in indexes:
        eef = _eef_position(snapshots[index])
        pos = _entity_position(snapshots[index], target)
        if eef is None or pos is None:
            distances.append((index, None))
        else:
            distances.append((index, math.dist(eef, pos)))
    known = [(i, d) for i, d in distances if d is not None]
    if not known:
        events.append(_event("approach", "unevaluable",
                             reason="EEF or target position unavailable"))
    else:
        hit = next(((i, d) for i, d in known
                    if d <= params.approach_distance_m), None)
        gaps_before = bool(hit) and any(
            d is None for i, d in distances if i < hit[0])
        if hit and not gaps_before:
            events.append(_event("approach", "detected", hit[0],
                                 {"distance_m": hit[1]}))
        elif hit:
            events.append(_event("approach", "ambiguous", hit[0],
                                 {"distance_m": hit[1]},
                                 "missing distance before first approach"))
        else:
            min_index, min_distance = min(known, key=lambda x: x[1])
            if min_distance <= (params.approach_distance_m
                                + params.approach_ambiguous_margin_m):
                events.append(_event("approach", "ambiguous", min_index,
                                     {"min_distance_m": min_distance},
                                     "within ambiguous margin"))
            elif any(d is None for _, d in distances):
                events.append(_event("approach", "unevaluable",
                                     evidence={"min_distance_m": min_distance},
                                     reason="missing distance in series"))
            else:
                events.append(_event("approach", "not_detected",
                                     evidence={"min_distance_m": min_distance}))

    # -- gripper contact onset ------------------------------------------
    contact_values = [(i, _contact_value(snapshots[i], "gripper", target,
                                         "gripper_object")) for i in indexes]
    contact_status, contact_index = _onset(contact_values)
    events.append(_event("gripper_contact", contact_status, contact_index,
                         reason=None if contact_status == "detected" else
                         "contact onset not cleanly observable"))

    # -- grasp attempt: contact plus gripper closing within window ------
    grasp_status, grasp_index = "unevaluable", None
    grasp_evidence: dict = {}
    if params.contact_required_for_grasp and contact_index is None:
        grasp_status = ("not_detected" if contact_status == "not_detected"
                        else "unevaluable")
        grasp_evidence = {"contact_status": contact_status}
    else:
        start = contact_index if contact_index is not None else indexes[0] if indexes else 0
        window = [i for i in indexes
                  if start <= i <= start + params.grasp_window_steps]
        closed_at = None
        ambiguous_at = None
        unknown = False
        for i in window:
            value = _gripper_max_abs_qpos(snapshots[i])
            if value is None:
                unknown = True
            elif value <= params.gripper_closed_qpos_max:
                closed_at = (i, value)
                break
            elif value <= (params.gripper_closed_qpos_max
                           + params.gripper_ambiguous_margin):
                ambiguous_at = ambiguous_at or (i, value)
        if closed_at is not None:
            grasp_index = closed_at[0]
            grasp_status = ("ambiguous" if contact_status == "ambiguous"
                            else "detected")
            grasp_evidence = {"gripper_max_abs_qpos": closed_at[1],
                              "contact_state_index": contact_index}
        elif ambiguous_at is not None:
            grasp_status, grasp_index = "ambiguous", ambiguous_at[0]
            grasp_evidence = {"gripper_max_abs_qpos": ambiguous_at[1]}
        elif unknown:
            grasp_status = "unevaluable"
            grasp_evidence = {"reason": "gripper qpos unavailable in window"}
        else:
            grasp_status = "not_detected"
    events.append(_event("grasp_attempt", grasp_status, grasp_index,
                         grasp_evidence))

    # -- lift: target rises by lift_height_m from the grasp reference ---
    reference_index = grasp_index if grasp_index is not None else contact_index
    if reference_index is None:
        events.append(_event("lift", "unevaluable",
                             reason="no grasp/contact reference state"))
    else:
        reference_pos = _entity_position(snapshots.get(reference_index), target)
        if reference_pos is None:
            events.append(_event("lift", "unevaluable",
                                 reason="target position unavailable at reference"))
        else:
            rises: list[tuple[int, Optional[float]]] = []
            for i in indexes:
                if i < reference_index:
                    continue
                pos = _entity_position(snapshots[i], target)
                rises.append((i, None if pos is None
                              else pos[2] - reference_pos[2]))
            hit = next(((i, r) for i, r in rises
                        if r is not None and r >= params.lift_height_m), None)
            known_rises = [(i, r) for i, r in rises if r is not None]
            if hit:
                gaps = any(r is None for i, r in rises if i < hit[0])
                events.append(_event("lift",
                                     "ambiguous" if gaps else "detected",
                                     hit[0], {"rise_m": hit[1],
                                              "reference_state_index": reference_index}))
            elif not known_rises:
                events.append(_event("lift", "unevaluable",
                                     reason="target position unavailable"))
            else:
                max_index, max_rise = max(known_rises, key=lambda x: x[1])
                if max_rise >= (params.lift_height_m
                                - params.lift_ambiguous_margin_m):
                    events.append(_event("lift", "ambiguous", max_index,
                                         {"max_rise_m": max_rise},
                                         "within ambiguous margin"))
                elif any(r is None for _, r in rises):
                    events.append(_event("lift", "unevaluable",
                                         evidence={"max_rise_m": max_rise},
                                         reason="missing target position"))
                else:
                    events.append(_event("lift", "not_detected",
                                         evidence={"max_rise_m": max_rise}))

    # -- release: gripper opens and contact ends after grasp ------------
    if grasp_index is None:
        events.append(_event("release", "unevaluable",
                             reason="no grasp attempt reference state"))
    else:
        release_status, release_index = "not_detected", None
        saw_unknown = False
        for i in indexes:
            if i <= grasp_index:
                continue
            value = _gripper_max_abs_qpos(snapshots[i])
            contact = _contact_value(snapshots[i], "gripper", target,
                                     "gripper_object")
            if value is None or contact is None:
                saw_unknown = True
                continue
            if value > (params.gripper_closed_qpos_max
                        + params.gripper_ambiguous_margin) and contact is False:
                release_status, release_index = "detected", i
                break
        if release_status != "detected" and saw_unknown:
            release_status = "unevaluable"
        events.append(_event("release", release_status, release_index))

    # -- placement: contain/ontop relation to the placement target ------
    if params.placement_target_id is None:
        events.append(_event("placement", "unevaluable",
                             reason="placement_target_id not specified"))
    else:
        values = [(i, _relation_value(snapshots[i], target,
                                      params.placement_target_id))
                  for i in indexes]
        status, index = _onset(values)
        events.append(_event("placement", status, index,
                             {"placement_target_id": params.placement_target_id}))

    return {
        "params": params.to_dict(),
        "params_sha256": params.sha256,
        "state_indexes": indexes,
        "events": events,
    }
