"""Plan-event matching for category D (operation plan / action policy).

Category D information fixes the target and goal (category C) and
specifies how to act on them: subtask order, path or direction,
operation location, and stage switching.  This module checks whether
the observed behaviour followed a pre-registered *set* of allowed
plans, using only the environment-step snapshot series produced by
``research.reasoning_transfer.recording.env_events.extract_snapshot_series``.
It does not use native actions, policy-call counts, or task success, so
the same rule applies to SmolVLA, pi0.5, and X-VLA.

Operational definition
----------------------
From the snapshot series the module extracts an ordered event sequence.
Event keys are ``"<kind>:<entity_id>"`` (placement is
``"placement:<entity_id>:<site_or_fixture_id>"``):

- ``approach:<id>``: EEF first enters ``approach_distance_m`` of the
  entity after having been observed outside it (initial proximity alone
  is not an approach event, as in the category C detector).
- ``contact:<id>``: gripper-object contact onset (False -> True).
- ``release:<id>``: gripper-object contact offset (True -> False).
- ``lift:<id>``: entity height first exceeds its window-baseline
  height by ``lift_height_m``.
- ``joint_open:<id>`` / ``joint_close:<id>``: fixture ``is_open`` /
  ``is_close`` onset.
- ``joint_move:<id>``: any joint-state component first differs from
  its window-baseline value by ``joint_change_threshold``.
- ``placement:<id>:<other>``: contain-or-ontop relation onset.

Only the first onset of each event key inside the observation window is
kept; the sequence is ordered by ``state_index``.  Events whose inputs
are missing (position, contact, relation, joint state) are reported as
unevaluable inputs instead of being estimated.

An allowed plan is a registered event sequence; behaviour matches a
plan when the plan sequence is a subsequence of the observed sequence
(extra observed events are allowed unless registered as forbidden).
Several allowed plans may be registered, so multiple valid routes are
accepted.  In addition, precedence constraints ``(before, after)`` and
switch conditions ``(trigger, gated)`` are checked separately:

- precedence: if ``after`` occurs, ``before`` must occur strictly
  earlier; otherwise ``order_violation``.  Both at the same
  ``state_index`` is ``ambiguous`` (order inside one environment step
  cannot be resolved from step-end snapshots).
- switch: ``gated`` must not occur before ``trigger`` has occurred;
  otherwise ``switch_condition_unmet``.  Same-step trigger and gated
  events are ``ambiguous``.

Region conditions (path / operation location) are axis-aligned boxes
registered before results are seen.  ``mode="enter"`` requires the
subject (EEF or an entity) to be inside the box at some entry of the
window; ``mode="avoid"`` requires it never to be inside.  A region
whose geometry is not registered (``center`` / ``half_extents`` is
``None``) or whose subject position is missing is
``region_unevaluable``: current snapshots record entity and site
representative points but not site size or shape, so region geometry
cannot be reconstructed from the record alone and is never estimated.

Result statuses: ``aligned`` (some allowed plan matched and no
constraint was violated), ``not_aligned`` (no plan matched, or a
precedence / switch / forbidden / region condition was violated),
``ambiguous`` (order inside one step cannot be resolved), and
``unevaluable`` (missing inputs or unregistered region geometry).
``ambiguous`` / ``unevaluable`` must not be counted as
semantic-alignment failures.  Violations and unevaluable reasons are
returned as separate lists so order violations, unmet switch
conditions, and region unevaluability can be counted apart.

All parameters are required and have no defaults: thresholds and
regions are research choices that must be registered before results
are seen.  The result carries the parameters and their SHA-256.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

__all__ = [
    "AllowedPlan",
    "AllowedPolicy",
    "DPairRecord",
    "PairDifference",
    "PathCondition",
    "PlanParams",
    "RegionCondition",
    "aggregate_d_pairs",
    "build_d_pair_record",
    "check_pair_identifiability",
    "check_plan",
    "check_policy",
    "extract_plan_events",
]

STATUSES = ("aligned", "not_aligned", "ambiguous", "unevaluable")

# Branch outcomes registered for the category D pair metric.  The
# single ``ambiguous`` status of a policy check is split here into two
# kinds that must not be aggregated alike:
#
# - ``ambiguous_behavioral``: behaviour was observed, but it does not
#   identify which of the pair's expected policies was followed.  This
#   is a result of the model's policy reflection, so the pair stays in
#   the metric denominator as not aligned; excluding it would reward
#   models whose behaviour is often unidentifiable.
# - ``ambiguous_measurement``: the record granularity cannot resolve
#   the outcome (for example events inside one environment step whose
#   order is unknown).  This is a measurement limit, not a model
#   failure, so the pair is excluded from the denominator and counted
#   separately with its reason.
#
# The unsplit ``ambiguous`` is not a valid branch status: registering
# it would silently mix the two kinds above.
BRANCH_STATUSES = (
    "aligned",
    "not_aligned",
    "ambiguous_behavioral",
    "ambiguous_measurement",
    "unevaluable",
)


@dataclass(frozen=True)
class PlanParams:
    """Pre-registered parameters for plan-event extraction.

    Every field is required; there are no defaults.
    ``observation_end_state_index`` may be ``None`` to observe through
    the end of the series, but the field itself must be supplied.
    """

    observation_start_state_index: int
    observation_end_state_index: Optional[int]
    approach_distance_m: float
    lift_height_m: float
    joint_change_threshold: float

    def __post_init__(self) -> None:
        start = self.observation_start_state_index
        if isinstance(start, bool) or not isinstance(start, int) or start < 0:
            raise ValueError(
                "observation_start_state_index must be a non-negative int"
            )
        end = self.observation_end_state_index
        if end is not None and (
            isinstance(end, bool) or not isinstance(end, int) or end < start
        ):
            raise ValueError(
                "observation_end_state_index must be None or an int >= "
                "observation_start_state_index"
            )
        for name in (
            "approach_distance_m",
            "lift_height_m",
            "joint_change_threshold",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(float(value)) or float(value) <= 0:
                raise ValueError(f"{name} must be positive and finite")

    def to_dict(self) -> dict:
        return {
            "observation_start_state_index": int(
                self.observation_start_state_index
            ),
            "observation_end_state_index": self.observation_end_state_index,
            "approach_distance_m": float(self.approach_distance_m),
            "lift_height_m": float(self.lift_height_m),
            "joint_change_threshold": float(self.joint_change_threshold),
        }

    def sha256(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class AllowedPlan:
    """One registered allowed plan: an event sequence plus forbiddens."""

    plan_id: str
    event_sequence: tuple
    forbidden_events: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.plan_id, str) or not self.plan_id:
            raise ValueError("plan_id must be a non-empty string")
        for name in ("event_sequence", "forbidden_events"):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(
                value, (tuple, list)
            ):
                raise ValueError(f"{name} must be a tuple or list of strings")
            object.__setattr__(self, name, tuple(value))
            if any(not isinstance(item, str) or not item for item in value):
                raise ValueError(f"{name} items must be non-empty strings")

    def to_dict(self) -> dict:
        return {
            "plan_id": self.plan_id,
            "event_sequence": list(self.event_sequence),
            "forbidden_events": list(self.forbidden_events),
        }


@dataclass(frozen=True)
class RegionCondition:
    """One registered path / operation-location region condition.

    ``subject_id`` is ``"eef"`` or an entity ID.  ``center`` and
    ``half_extents`` are the axis-aligned box geometry; either may be
    ``None`` to record that the geometry is not registered, in which
    case the condition is ``region_unevaluable`` rather than estimated.
    """

    region_id: str
    subject_id: str
    mode: str
    center: Optional[tuple]
    half_extents: Optional[tuple]

    def __post_init__(self) -> None:
        if not isinstance(self.region_id, str) or not self.region_id:
            raise ValueError("region_id must be a non-empty string")
        if not isinstance(self.subject_id, str) or not self.subject_id:
            raise ValueError("subject_id must be a non-empty string")
        if self.mode not in ("enter", "avoid"):
            raise ValueError('mode must be "enter" or "avoid"')
        for name in ("center", "half_extents"):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, (str, bytes))
                or not isinstance(value, (tuple, list))
                or len(value) != 3
                or any(
                    isinstance(item, bool)
                    or not isinstance(item, (int, float))
                    or not math.isfinite(float(item))
                    for item in value
                )
            ):
                raise ValueError(f"{name} must be None or a finite vec3")
            object.__setattr__(
                self, name, tuple(float(item) for item in value)
            )
        if self.half_extents is not None and any(
            item < 0 for item in self.half_extents
        ):
            raise ValueError("half_extents must be non-negative")

    def to_dict(self) -> dict:
        return {
            "region_id": self.region_id,
            "subject_id": self.subject_id,
            "mode": self.mode,
            "center": list(self.center) if self.center is not None else None,
            "half_extents": (
                list(self.half_extents)
                if self.half_extents is not None
                else None
            ),
        }


def _vec3(value: Any) -> Optional[list]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        return None
    out = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        number = float(item)
        if not math.isfinite(number):
            return None
        out.append(number)
    return out


def _bool_or_none(value: Any) -> Optional[bool]:
    return value if isinstance(value, bool) else None


def _window(series: Sequence, params: PlanParams) -> tuple:
    """Return (entries, error) for the registered observation window.

    ``entries`` is a list of ``(state_index, snapshot)`` in series
    order.  ``error`` is a ``(reason_code, reason)`` pair or ``None``.
    """
    if not series:
        return [], ("series_empty", "snapshot series is empty")
    start = params.observation_start_state_index
    end = params.observation_end_state_index
    entries = []
    for entry in series:
        if not isinstance(entry, Mapping):
            return [], ("series_entry_invalid", "series entry is not a mapping")
        state_index = entry.get("state_index")
        if isinstance(state_index, bool) or not isinstance(state_index, int):
            return [], (
                "series_entry_invalid",
                "series entry has no integer state_index",
            )
        if state_index < start or (end is not None and state_index > end):
            continue
        snapshot = entry.get("snapshot")
        if not isinstance(snapshot, Mapping):
            return [], ("snapshot_missing", "snapshot missing in window entry")
        entries.append((state_index, snapshot))
    if not entries:
        return [], (
            "observation_window_empty",
            "no snapshot entries inside the observation window",
        )
    indices = [item[0] for item in entries]
    if indices[0] != start:
        return [], (
            "observation_window_start_missing",
            "the registered window start state_index is not in the series",
        )
    if len(set(indices)) != len(indices) or indices != sorted(indices):
        return [], (
            "state_index_not_increasing",
            "state_index values must be strictly increasing",
        )
    for previous, current in zip(indices, indices[1:]):
        if current != previous + 1:
            return [], (
                "state_index_gap",
                "missing environment steps inside the observation window "
                "could hide plan events",
            )
    if end is not None and indices[-1] < end:
        return [], (
            "observation_window_incomplete",
            "the series ends before the registered observation window end",
        )
    return entries, None


def _entities(snapshot: Mapping) -> tuple:
    """Return ({entity_id: entity}, duplicate_id|None)."""
    entities: dict = {}
    raw = snapshot.get("entities")
    if isinstance(raw, (list, tuple)):
        for entity in raw:
            if not isinstance(entity, Mapping):
                continue
            entity_id = entity.get("id")
            if not isinstance(entity_id, str):
                continue
            if entity_id in entities:
                return entities, entity_id
            entities[entity_id] = entity
    return entities, None


def _eef_position(snapshot: Mapping) -> Optional[list]:
    eef = snapshot.get("eef")
    if isinstance(eef, Mapping):
        return _vec3(eef.get("position"))
    return None


def _gripper_contacts(snapshot: Mapping) -> dict:
    """{entity_id: bool|None} for gripper-object contact entries."""
    contacts: dict = {}
    raw = snapshot.get("contacts")
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("kind") != "gripper_object":
                continue
            a, b = entry.get("a"), entry.get("b")
            other = b if a == "gripper" else a if b == "gripper" else None
            if isinstance(other, str):
                contacts[other] = _bool_or_none(entry.get("contact"))
    return contacts


def _relations(snapshot: Mapping) -> dict:
    """{(a, b): bool|None}: contain-or-ontop, None when unknown."""
    relations: dict = {}
    raw = snapshot.get("relations")
    if isinstance(raw, (list, tuple)):
        for entry in raw:
            if not isinstance(entry, Mapping):
                continue
            a, b = entry.get("a"), entry.get("b")
            if not isinstance(a, str) or not isinstance(b, str):
                continue
            contain = _bool_or_none(entry.get("contain"))
            ontop = _bool_or_none(entry.get("ontop"))
            if contain or ontop:
                relations[(a, b)] = True
            elif contain is False and ontop is False:
                relations[(a, b)] = False
            else:
                relations[(a, b)] = None
    return relations


def extract_plan_events(series: Sequence, params: PlanParams) -> dict:
    """Extract the ordered plan-event sequence from a snapshot series.

    Returns ``{"status", "reason_code", "events", "unevaluable_inputs",
    "observed_state_indices", "params", "params_sha256"}`` where each
    event is ``{"event", "state_index"}`` and only the first onset of
    each event key is kept.  ``status`` is ``"ok"`` or
    ``"unevaluable"`` (window problems); per-event missing inputs are
    listed in ``unevaluable_inputs`` and never estimated.
    """
    entries, error = _window(series, params)
    base = {
        "events": [],
        "unevaluable_inputs": [],
        "observed_state_indices": [item[0] for item in entries],
        "params": params.to_dict(),
        "params_sha256": params.sha256(),
    }
    if error is not None:
        return {
            "status": "unevaluable",
            "reason_code": error[0],
            "reason": error[1],
            **base,
        }

    approach = float(params.approach_distance_m)
    lift_height = float(params.lift_height_m)
    joint_threshold = float(params.joint_change_threshold)

    events: list = []
    seen: set = set()
    unevaluable_inputs: list = []

    def record(key: str, state_index: int) -> None:
        if key not in seen:
            seen.add(key)
            events.append({"event": key, "state_index": state_index})

    noted_unevaluable: set = set()

    def note_unevaluable(key: str, state_index: int, reason: str) -> None:
        # First occurrence per event key only, so a relation that stays
        # unknown for the whole window is counted once, not per step.
        if key in noted_unevaluable:
            return
        noted_unevaluable.add(key)
        unevaluable_inputs.append(
            {"event": key, "state_index": state_index, "reason": reason}
        )

    baseline_index, baseline = entries[0]
    baseline_entities, duplicate = _entities(baseline)
    if duplicate is not None:
        return {
            "status": "unevaluable",
            "reason_code": "entity_id_duplicated",
            "reason": f"duplicate entity id in snapshot: {duplicate}",
            **base,
        }
    baseline_eef = _eef_position(baseline)
    baseline_z: dict = {}
    baseline_joint: dict = {}
    armed: dict = {}
    for entity_id, entity in baseline_entities.items():
        position = _vec3(entity.get("position"))
        baseline_z[entity_id] = position[2] if position else None
        joint = entity.get("joint_state")
        baseline_joint[entity_id] = (
            [float(item) for item in joint]
            if isinstance(joint, (list, tuple))
            and joint
            and all(
                isinstance(item, (int, float)) and not isinstance(item, bool)
                for item in joint
            )
            else None
        )
        if baseline_eef is not None and position is not None:
            distance = math.sqrt(
                sum((x - y) ** 2 for x, y in zip(baseline_eef, position))
            )
            armed[entity_id] = distance > approach
        else:
            armed[entity_id] = False

    previous_contacts = _gripper_contacts(baseline)
    previous_relations = _relations(baseline)
    previous_open = {
        entity_id: _bool_or_none(entity.get("is_open"))
        for entity_id, entity in baseline_entities.items()
    }
    previous_close = {
        entity_id: _bool_or_none(entity.get("is_close"))
        for entity_id, entity in baseline_entities.items()
    }

    for state_index, snapshot in entries[1:]:
        entities, duplicate = _entities(snapshot)
        if duplicate is not None:
            return {
                "status": "unevaluable",
                "reason_code": "entity_id_duplicated",
                "reason": f"duplicate entity id in snapshot: {duplicate}",
                **base,
            }
        eef_position = _eef_position(snapshot)
        contacts = _gripper_contacts(snapshot)
        relations = _relations(snapshot)

        for entity_id in sorted(entities):
            entity = entities[entity_id]
            position = _vec3(entity.get("position"))

            # approach
            key = f"approach:{entity_id}"
            if key not in seen:
                if eef_position is None or position is None:
                    note_unevaluable(key, state_index, "position_missing")
                else:
                    distance = math.sqrt(
                        sum(
                            (x - y) ** 2
                            for x, y in zip(eef_position, position)
                        )
                    )
                    if armed.get(entity_id) and distance <= approach:
                        record(key, state_index)
                    if distance > approach:
                        armed[entity_id] = True

            # lift
            key = f"lift:{entity_id}"
            if key not in seen:
                base_z = baseline_z.get(entity_id)
                if position is None or base_z is None:
                    note_unevaluable(key, state_index, "position_missing")
                elif position[2] >= base_z + lift_height:
                    record(key, state_index)

            # joint open / close / move
            is_open = _bool_or_none(entity.get("is_open"))
            if (
                is_open is True
                and previous_open.get(entity_id) is False
            ):
                record(f"joint_open:{entity_id}", state_index)
            is_close = _bool_or_none(entity.get("is_close"))
            if (
                is_close is True
                and previous_close.get(entity_id) is False
            ):
                record(f"joint_close:{entity_id}", state_index)
            key = f"joint_move:{entity_id}"
            if key not in seen:
                base_joint = baseline_joint.get(entity_id)
                joint = entity.get("joint_state")
                current_joint = (
                    [float(item) for item in joint]
                    if isinstance(joint, (list, tuple))
                    and joint
                    and all(
                        isinstance(item, (int, float))
                        and not isinstance(item, bool)
                        for item in joint
                    )
                    else None
                )
                if base_joint is None or current_joint is None:
                    if entity.get("kind") == "fixture":
                        note_unevaluable(
                            key, state_index, "joint_state_missing"
                        )
                elif len(base_joint) != len(current_joint):
                    note_unevaluable(
                        key, state_index, "joint_state_shape_changed"
                    )
                elif any(
                    abs(now - base) >= joint_threshold
                    for now, base in zip(current_joint, base_joint)
                ):
                    record(key, state_index)

            # gripper contact onset / offset
            contact = contacts.get(entity_id)
            previous = previous_contacts.get(entity_id)
            if contact is None or previous is None:
                if entity_id in contacts or entity_id in previous_contacts:
                    note_unevaluable(
                        f"contact:{entity_id}",
                        state_index,
                        "contact_unknown",
                    )
            elif contact and not previous:
                record(f"contact:{entity_id}", state_index)
            elif previous and not contact:
                record(f"release:{entity_id}", state_index)

        for (a, b), value in sorted(relations.items()):
            key = f"placement:{a}:{b}"
            previous = previous_relations.get((a, b))
            if value is None or previous is None:
                if key not in seen:
                    note_unevaluable(key, state_index, "relation_unknown")
            elif value and not previous:
                record(key, state_index)

        previous_contacts = contacts
        previous_relations = relations
        previous_open = {
            entity_id: _bool_or_none(entity.get("is_open"))
            for entity_id, entity in entities.items()
        }
        previous_close = {
            entity_id: _bool_or_none(entity.get("is_close"))
            for entity_id, entity in entities.items()
        }

    events.sort(key=lambda item: (item["state_index"], item["event"]))
    return {
        "status": "ok",
        "reason_code": "events_extracted",
        "reason": "plan events extracted from the snapshot series",
        **{**base, "events": events, "unevaluable_inputs": unevaluable_inputs},
    }


def _is_subsequence(plan: Sequence, observed: Sequence) -> bool:
    iterator = iter(observed)
    return all(any(item == candidate for candidate in iterator) for item in plan)


def _region_result(
    entries: list, condition: RegionCondition
) -> dict:
    """Evaluate one region condition over window entries."""
    result = {
        "region_id": condition.region_id,
        "subject_id": condition.subject_id,
        "mode": condition.mode,
        "status": None,
        "reason_code": None,
        "first_inside_state_index": None,
    }
    if condition.center is None or condition.half_extents is None:
        result["status"] = "unevaluable"
        result["reason_code"] = "region_geometry_not_registered"
        return result
    missing = False
    for state_index, snapshot in entries:
        if condition.subject_id == "eef":
            position = _eef_position(snapshot)
        else:
            entities, _duplicate = _entities(snapshot)
            entity = entities.get(condition.subject_id)
            position = (
                _vec3(entity.get("position")) if entity is not None else None
            )
        if position is None:
            missing = True
            continue
        inside = all(
            abs(position[axis] - condition.center[axis])
            <= condition.half_extents[axis]
            for axis in range(3)
        )
        if inside and result["first_inside_state_index"] is None:
            result["first_inside_state_index"] = state_index
    if missing and result["first_inside_state_index"] is None:
        result["status"] = "unevaluable"
        result["reason_code"] = "region_subject_position_missing"
        return result
    entered = result["first_inside_state_index"] is not None
    if condition.mode == "enter":
        result["status"] = "satisfied" if entered else "violated"
        result["reason_code"] = (
            "region_entered" if entered else "region_not_entered"
        )
    else:
        result["status"] = "violated" if entered else "satisfied"
        result["reason_code"] = (
            "region_entered_avoid" if entered else "region_avoided"
        )
    return result


def check_plan(
    series: Sequence,
    params: PlanParams,
    allowed_plans: Sequence,
    precedence_constraints: Sequence,
    switch_conditions: Sequence,
    region_conditions: Sequence,
) -> dict:
    """Match observed plan events against registered allowed plans.

    ``allowed_plans`` is a sequence of :class:`AllowedPlan`;
    ``precedence_constraints`` and ``switch_conditions`` are sequences
    of ``(before, after)`` / ``(trigger, gated)`` event-key pairs;
    ``region_conditions`` is a sequence of :class:`RegionCondition`.
    All four must be supplied (possibly empty).  The result status is
    ``aligned`` / ``not_aligned`` / ``ambiguous`` / ``unevaluable``;
    violations, ambiguous reasons, and unevaluable reasons are listed
    separately so they can be counted apart.
    """
    extraction = extract_plan_events(series, params)
    registration = {
        "allowed_plans": [plan.to_dict() for plan in allowed_plans],
        "precedence_constraints": [
            list(pair) for pair in precedence_constraints
        ],
        "switch_conditions": [list(pair) for pair in switch_conditions],
        "region_conditions": [
            condition.to_dict() for condition in region_conditions
        ],
    }
    registration_sha256 = hashlib.sha256(
        json.dumps(
            {"params": params.to_dict(), **registration},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    result = {
        "status": None,
        "matched_plan_id": None,
        "events": extraction["events"],
        "violations": [],
        "ambiguous_reasons": [],
        "unevaluable_reasons": [],
        "region_results": [],
        "unevaluable_inputs": extraction["unevaluable_inputs"],
        "observed_state_indices": extraction["observed_state_indices"],
        "params": params.to_dict(),
        "params_sha256": params.sha256(),
        "registration": registration,
        "registration_sha256": registration_sha256,
    }
    if extraction["status"] != "ok":
        result["status"] = "unevaluable"
        result["unevaluable_reasons"].append(
            {
                "reason_code": extraction["reason_code"],
                "reason": extraction["reason"],
            }
        )
        return result
    if not allowed_plans:
        result["status"] = "unevaluable"
        result["unevaluable_reasons"].append(
            {
                "reason_code": "no_allowed_plan_registered",
                "reason": "at least one allowed plan must be registered",
            }
        )
        return result

    first_index: dict = {}
    for event in extraction["events"]:
        first_index.setdefault(event["event"], event["state_index"])
    observed_keys = [event["event"] for event in extraction["events"]]

    matched = None
    for plan in allowed_plans:
        if _is_subsequence(plan.event_sequence, observed_keys):
            matched = plan
            break
    if matched is not None:
        result["matched_plan_id"] = matched.plan_id
        for forbidden in matched.forbidden_events:
            if forbidden in first_index:
                result["violations"].append(
                    {
                        "reason_code": "forbidden_event",
                        "event": forbidden,
                        "state_index": first_index[forbidden],
                        "plan_id": matched.plan_id,
                    }
                )
    else:
        result["violations"].append(
            {
                "reason_code": "no_allowed_plan_matched",
                "observed_events": observed_keys,
            }
        )

    for before, after in precedence_constraints:
        if after not in first_index:
            continue
        if before not in first_index:
            result["violations"].append(
                {
                    "reason_code": "order_violation",
                    "before": before,
                    "after": after,
                    "detail": "predecessor_missing",
                }
            )
        elif first_index[after] < first_index[before]:
            result["violations"].append(
                {
                    "reason_code": "order_violation",
                    "before": before,
                    "after": after,
                    "detail": "after_before_predecessor",
                }
            )
        elif first_index[after] == first_index[before]:
            result["ambiguous_reasons"].append(
                {
                    "reason_code": "same_step_order_unresolvable",
                    "before": before,
                    "after": after,
                    "state_index": first_index[after],
                }
            )

    for trigger, gated in switch_conditions:
        if gated not in first_index:
            continue
        if trigger not in first_index or (
            first_index[gated] < first_index[trigger]
        ):
            result["violations"].append(
                {
                    "reason_code": "switch_condition_unmet",
                    "trigger": trigger,
                    "gated": gated,
                }
            )
        elif first_index[gated] == first_index[trigger]:
            result["ambiguous_reasons"].append(
                {
                    "reason_code": "same_step_switch_unresolvable",
                    "trigger": trigger,
                    "gated": gated,
                    "state_index": first_index[gated],
                }
            )

    entries, _error = _window(series, params)
    for condition in region_conditions:
        region = _region_result(entries, condition)
        result["region_results"].append(region)
        if region["status"] == "unevaluable":
            result["unevaluable_reasons"].append(
                {
                    "reason_code": "region_unevaluable",
                    "region_id": condition.region_id,
                    "detail": region["reason_code"],
                }
            )
        elif region["status"] == "violated":
            result["violations"].append(
                {
                    "reason_code": "region_violation",
                    "region_id": condition.region_id,
                    "detail": region["reason_code"],
                }
            )

    if result["unevaluable_reasons"]:
        result["status"] = "unevaluable"
    elif result["violations"]:
        result["status"] = "not_aligned"
    elif result["ambiguous_reasons"]:
        result["status"] = "ambiguous"
    else:
        result["status"] = "aligned"
    return result


# ---------------------------------------------------------------------------
# Integrated policy checking and pair aggregation (category D completion)
# ---------------------------------------------------------------------------
#
# ``check_plan`` above reports event-sequence matching, precedence,
# switch, and region conditions, but a category D proposition is one
# registered *policy*: an event sequence together with its own order,
# switch, region, and ordered-path conditions.  ``check_policy``
# evaluates each registered allowed policy as a whole and returns one
# integrated status.  Several allowed policies may be registered; the
# behaviour is ``aligned`` when at least one policy is fully satisfied,
# so multiple valid routes / orders are accepted without forcing a
# single model trajectory.
#
# Direction / path information is registered as a ``PathCondition``:
# an ordered sequence of regions the subject must enter in order.
# First-entry state indices must strictly increase; a decrease is a
# ``path_violation``, equal adjacent indices are ``ambiguous`` (order
# inside one environment step cannot be resolved), a region that is
# never entered is a ``path_violation``, and a region whose geometry
# is not registered (or whose subject position is missing) makes the
# policy ``unevaluable`` instead of being estimated.
#
# Per-policy status precedence: a definite violation decides
# ``not_aligned`` even if another condition is unevaluable (both are
# still listed separately); otherwise unevaluable, then ambiguous,
# then aligned.  Across policies: any aligned policy decides
# ``aligned``; otherwise an unevaluable policy keeps the whole result
# ``unevaluable`` (it might have matched), then ambiguous, then
# ``not_aligned`` only when every allowed policy is definitely
# violated.
#
# A pair can only identify information use when the two branches'
# allowed policies cannot both be satisfied by the same observed
# behaviour.  Each pair therefore registers, before results are
# seen, a ``PairDifference``: one distinguishing event signature per
# branch.  ``check_pair_identifiability`` verifies mechanically that
# every allowed policy of a branch guarantees its signature (the
# signature events are required, directly or through precedence /
# switch predecessors, in that order) and that no allowed policy of
# the other branch can contain that signature at all.  When either
# check fails the allowed policies may overlap -- the same observed
# action sequence could satisfy both branches -- so the pair is
# excluded before execution as not identifiable.  The check is
# conservative: region / path conditions are ignored when testing
# overlap (an over-approximation of each policy's event language),
# so a pair distinguished only by region geometry is excluded
# rather than scored.  Even for an identifiable pair, both branches
# being ``aligned`` is not enough for the numerator: the registered
# difference must actually be observed (each branch's signature in
# strictly increasing state_index order, and the two observed event
# sequences not identical).  Aligned branches without the expected
# difference are behavioural non-response and stay in the
# denominator; a difference that measurement cannot resolve
# (same-step signature order, missing branch record) is
# measurement-unevaluable and excluded by reason.
#
# ``aggregate_d_pairs`` computes the category D pair metric from
# per-branch integrated statuses.  The denominator is the number of
# pre-registered evaluable pairs (input retention and policy validity
# confirmed, required records present, independent basic-operation
# check passed) whose outcome is not measurement-unevaluable: pairs
# aligned on both branches (the numerator), pairs with a definite
# mismatch on either branch, and pairs whose observed behaviour does
# not identify the expected policy (``ambiguous_behavioral``) all stay
# in the denominator, so more unidentifiable behaviour can never raise
# the rate.  Pairs that measurement cannot judge (same-step order
# unknown, missing records or geometry, missing branch input) are
# excluded from the denominator and reported by reason together with
# the judgeable coverage.  Presented / retained / validity-confirmed
# proposition counts and pre-registered evaluable pairs are reported
# separately.


def _validate_pairs(value: Any, name: str) -> tuple:
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (tuple, list)
    ):
        raise ValueError(f"{name} must be a tuple or list of pairs")
    pairs = []
    for pair in value:
        if (
            isinstance(pair, (str, bytes))
            or not isinstance(pair, (tuple, list))
            or len(pair) != 2
            or any(not isinstance(item, str) or not item for item in pair)
        ):
            raise ValueError(
                f"{name} items must be pairs of non-empty strings"
            )
        pairs.append((pair[0], pair[1]))
    return tuple(pairs)


@dataclass(frozen=True)
class PathCondition:
    """Ordered region passage: regions entered in the given order.

    ``regions`` is a tuple of :class:`RegionCondition` with
    ``mode="enter"``; geometry may be ``None`` to record that it is
    not registered, which makes the condition unevaluable.
    """

    path_id: str
    subject_id: str
    regions: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.path_id, str) or not self.path_id:
            raise ValueError("path_id must be a non-empty string")
        if not isinstance(self.subject_id, str) or not self.subject_id:
            raise ValueError("subject_id must be a non-empty string")
        if isinstance(self.regions, (str, bytes)) or not isinstance(
            self.regions, (tuple, list)
        ) or not self.regions:
            raise ValueError("regions must be a non-empty tuple")
        regions = tuple(self.regions)
        for region in regions:
            if not isinstance(region, RegionCondition):
                raise ValueError("regions items must be RegionCondition")
            if region.mode != "enter":
                raise ValueError('path regions must have mode "enter"')
            if region.subject_id != self.subject_id:
                raise ValueError(
                    "path region subject_id must match the path subject_id"
                )
        object.__setattr__(self, "regions", regions)

    def to_dict(self) -> dict:
        return {
            "path_id": self.path_id,
            "subject_id": self.subject_id,
            "regions": [region.to_dict() for region in self.regions],
        }


@dataclass(frozen=True)
class AllowedPolicy:
    """One registered allowed policy, evaluated as a whole.

    Every field is required; pass empty tuples for condition kinds
    the policy does not use.
    """

    policy_id: str
    event_sequence: tuple
    forbidden_events: tuple
    precedence_constraints: tuple
    switch_conditions: tuple
    region_conditions: tuple
    path_conditions: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id:
            raise ValueError("policy_id must be a non-empty string")
        for name in ("event_sequence", "forbidden_events"):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(
                value, (tuple, list)
            ):
                raise ValueError(f"{name} must be a tuple or list of strings")
            object.__setattr__(self, name, tuple(value))
            if any(not isinstance(item, str) or not item for item in value):
                raise ValueError(f"{name} items must be non-empty strings")
        object.__setattr__(
            self,
            "precedence_constraints",
            _validate_pairs(
                self.precedence_constraints, "precedence_constraints"
            ),
        )
        object.__setattr__(
            self,
            "switch_conditions",
            _validate_pairs(self.switch_conditions, "switch_conditions"),
        )
        for name, kind in (
            ("region_conditions", RegionCondition),
            ("path_conditions", PathCondition),
        ):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or not isinstance(
                value, (tuple, list)
            ):
                raise ValueError(f"{name} must be a tuple or list")
            value = tuple(value)
            if any(not isinstance(item, kind) for item in value):
                raise ValueError(f"{name} items must be {kind.__name__}")
            object.__setattr__(self, name, value)

    def to_dict(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "event_sequence": list(self.event_sequence),
            "forbidden_events": list(self.forbidden_events),
            "precedence_constraints": [
                list(pair) for pair in self.precedence_constraints
            ],
            "switch_conditions": [
                list(pair) for pair in self.switch_conditions
            ],
            "region_conditions": [
                condition.to_dict() for condition in self.region_conditions
            ],
            "path_conditions": [
                condition.to_dict() for condition in self.path_conditions
            ],
        }


def _path_result(entries: list, condition: PathCondition) -> dict:
    """Evaluate one ordered region-passage condition."""
    region_results = [
        _region_result(entries, region) for region in condition.regions
    ]
    result = {
        "path_id": condition.path_id,
        "subject_id": condition.subject_id,
        "status": None,
        "reason_code": None,
        "first_inside_state_indices": [
            item["first_inside_state_index"] for item in region_results
        ],
        "region_results": region_results,
    }
    if any(item["status"] == "unevaluable" for item in region_results):
        result["status"] = "unevaluable"
        result["reason_code"] = "path_region_unevaluable"
        return result
    indices = result["first_inside_state_indices"]
    if any(index is None for index in indices):
        result["status"] = "violated"
        result["reason_code"] = "path_region_not_entered"
        return result
    for previous, current in zip(indices, indices[1:]):
        if current < previous:
            result["status"] = "violated"
            result["reason_code"] = "path_order_violation"
            return result
    for previous, current in zip(indices, indices[1:]):
        if current == previous:
            result["status"] = "ambiguous"
            result["reason_code"] = "same_step_path_order_unresolvable"
            return result
    result["status"] = "satisfied"
    result["reason_code"] = "path_entered_in_order"
    return result


def _evaluate_policy(
    extraction: dict, entries: list, policy: AllowedPolicy
) -> dict:
    """Evaluate one allowed policy as a whole."""
    first_index: dict = {}
    for event in extraction["events"]:
        first_index.setdefault(event["event"], event["state_index"])
    observed_keys = [event["event"] for event in extraction["events"]]

    violations: list = []
    ambiguous_reasons: list = []
    unevaluable_reasons: list = []
    region_results: list = []
    path_results: list = []

    if not _is_subsequence(policy.event_sequence, observed_keys):
        violations.append(
            {
                "reason_code": "no_allowed_plan_matched",
                "policy_id": policy.policy_id,
                "observed_events": observed_keys,
            }
        )
    for forbidden in policy.forbidden_events:
        if forbidden in first_index:
            violations.append(
                {
                    "reason_code": "forbidden_event",
                    "event": forbidden,
                    "state_index": first_index[forbidden],
                    "policy_id": policy.policy_id,
                }
            )

    for before, after in policy.precedence_constraints:
        if after not in first_index:
            continue
        if before not in first_index:
            violations.append(
                {
                    "reason_code": "order_violation",
                    "before": before,
                    "after": after,
                    "detail": "predecessor_missing",
                }
            )
        elif first_index[after] < first_index[before]:
            violations.append(
                {
                    "reason_code": "order_violation",
                    "before": before,
                    "after": after,
                    "detail": "after_before_predecessor",
                }
            )
        elif first_index[after] == first_index[before]:
            ambiguous_reasons.append(
                {
                    "reason_code": "same_step_order_unresolvable",
                    "before": before,
                    "after": after,
                    "state_index": first_index[after],
                }
            )

    for trigger, gated in policy.switch_conditions:
        if gated not in first_index:
            continue
        if trigger not in first_index or (
            first_index[gated] < first_index[trigger]
        ):
            violations.append(
                {
                    "reason_code": "switch_condition_unmet",
                    "trigger": trigger,
                    "gated": gated,
                }
            )
        elif first_index[gated] == first_index[trigger]:
            ambiguous_reasons.append(
                {
                    "reason_code": "same_step_switch_unresolvable",
                    "trigger": trigger,
                    "gated": gated,
                    "state_index": first_index[gated],
                }
            )

    for condition in policy.region_conditions:
        region = _region_result(entries, condition)
        region_results.append(region)
        if region["status"] == "unevaluable":
            unevaluable_reasons.append(
                {
                    "reason_code": "region_unevaluable",
                    "region_id": condition.region_id,
                    "detail": region["reason_code"],
                }
            )
        elif region["status"] == "violated":
            violations.append(
                {
                    "reason_code": "region_violation",
                    "region_id": condition.region_id,
                    "detail": region["reason_code"],
                }
            )

    for condition in policy.path_conditions:
        path = _path_result(entries, condition)
        path_results.append(path)
        if path["status"] == "unevaluable":
            unevaluable_reasons.append(
                {
                    "reason_code": "region_unevaluable",
                    "path_id": condition.path_id,
                    "detail": path["reason_code"],
                }
            )
        elif path["status"] == "violated":
            violations.append(
                {
                    "reason_code": "path_violation",
                    "path_id": condition.path_id,
                    "detail": path["reason_code"],
                    "first_inside_state_indices": path[
                        "first_inside_state_indices"
                    ],
                }
            )
        elif path["status"] == "ambiguous":
            ambiguous_reasons.append(
                {
                    "reason_code": path["reason_code"],
                    "path_id": condition.path_id,
                    "first_inside_state_indices": path[
                        "first_inside_state_indices"
                    ],
                }
            )

    if violations:
        status = "not_aligned"
    elif unevaluable_reasons:
        status = "unevaluable"
    elif ambiguous_reasons:
        status = "ambiguous"
    else:
        status = "aligned"
    return {
        "policy_id": policy.policy_id,
        "status": status,
        # Every ambiguous reason this checker produces is a same-step
        # order that step-end snapshots cannot resolve, i.e. a
        # measurement limit, never behavioural ambiguity.
        "ambiguity_kind": (
            "measurement" if status == "ambiguous" else None
        ),
        "violations": violations,
        "ambiguous_reasons": ambiguous_reasons,
        "unevaluable_reasons": unevaluable_reasons,
        "region_results": region_results,
        "path_results": path_results,
    }


def check_policy(
    series: Sequence,
    params: PlanParams,
    allowed_policies: Sequence,
) -> dict:
    """Integrated category D policy check over allowed policies.

    ``allowed_policies`` is a sequence of :class:`AllowedPolicy`, each
    carrying its own event sequence, forbidden events, precedence
    constraints, switch conditions, region conditions, and ordered
    path conditions.  The behaviour is ``aligned`` when at least one
    policy is fully satisfied.  ``policy_results`` keeps every
    policy's own status and reasons so path violations, order
    violations, unmet switch conditions, same-step ambiguity, and
    missing region geometry can be counted apart.
    """
    extraction = extract_plan_events(series, params)
    registration = {
        "allowed_policies": [
            policy.to_dict() for policy in allowed_policies
        ],
    }
    registration_sha256 = hashlib.sha256(
        json.dumps(
            {"params": params.to_dict(), **registration},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    result = {
        "status": None,
        "ambiguity_kind": None,
        "matched_policy_id": None,
        "events": extraction["events"],
        "policy_results": [],
        "violations": [],
        "ambiguous_reasons": [],
        "unevaluable_reasons": [],
        "unevaluable_inputs": extraction["unevaluable_inputs"],
        "observed_state_indices": extraction["observed_state_indices"],
        "params": params.to_dict(),
        "params_sha256": params.sha256(),
        "registration": registration,
        "registration_sha256": registration_sha256,
    }
    if extraction["status"] != "ok":
        result["status"] = "unevaluable"
        result["unevaluable_reasons"].append(
            {
                "reason_code": extraction["reason_code"],
                "reason": extraction["reason"],
            }
        )
        return result
    if not allowed_policies:
        result["status"] = "unevaluable"
        result["unevaluable_reasons"].append(
            {
                "reason_code": "no_allowed_policy_registered",
                "reason": "at least one allowed policy must be registered",
            }
        )
        return result

    entries, _error = _window(series, params)
    policy_results = [
        _evaluate_policy(extraction, entries, policy)
        for policy in allowed_policies
    ]
    result["policy_results"] = policy_results
    statuses = [item["status"] for item in policy_results]
    if "aligned" in statuses:
        result["status"] = "aligned"
        result["matched_policy_id"] = policy_results[
            statuses.index("aligned")
        ]["policy_id"]
    elif "unevaluable" in statuses:
        result["status"] = "unevaluable"
    elif "ambiguous" in statuses:
        result["status"] = "ambiguous"
    else:
        result["status"] = "not_aligned"
    if result["status"] == "ambiguous":
        result["ambiguity_kind"] = "measurement"
    # Surface the reasons of the policies that decided the status;
    # every policy's full reasons stay in policy_results.
    deciding = [
        item for item in policy_results if item["status"] == result["status"]
    ]
    for item in deciding:
        result["violations"].extend(item["violations"])
        result["ambiguous_reasons"].extend(item["ambiguous_reasons"])
        result["unevaluable_reasons"].extend(item["unevaluable_reasons"])
    return result


@dataclass(frozen=True)
class PairDifference:
    """Pre-registered observable difference between a pair's branches.

    ``branch_signatures`` holds one distinguishing event signature
    per branch: an ordered tuple of event keys that behaviour
    following that branch's policy must exhibit, registered before
    results are seen.  The two signatures must differ; whether they
    actually separate the branches' allowed policies is verified
    mechanically by :func:`check_pair_identifiability`, not asserted
    by the registrant.
    """

    branch_signatures: tuple

    def __post_init__(self) -> None:
        if isinstance(self.branch_signatures, (str, bytes)) or not isinstance(
            self.branch_signatures, (tuple, list)
        ):
            raise ValueError(
                "branch_signatures must be a tuple of two signatures"
            )
        signatures = tuple(self.branch_signatures)
        if len(signatures) != 2:
            raise ValueError(
                "branch_signatures must hold exactly two branches"
            )
        normalized = []
        for signature in signatures:
            if isinstance(signature, (str, bytes)) or not isinstance(
                signature, (tuple, list)
            ) or not signature:
                raise ValueError(
                    "each branch signature must be a non-empty tuple "
                    "of event keys"
                )
            signature = tuple(signature)
            if any(
                not isinstance(item, str) or not item for item in signature
            ):
                raise ValueError(
                    "branch signature items must be non-empty strings"
                )
            if len(set(signature)) != len(signature):
                raise ValueError(
                    "branch signature events must be unique "
                    "(only first onsets are observed)"
                )
            normalized.append(signature)
        if normalized[0] == normalized[1]:
            raise ValueError(
                "branch signatures must differ between branches"
            )
        object.__setattr__(self, "branch_signatures", tuple(normalized))

    def to_dict(self) -> dict:
        return {
            "branch_signatures": [
                list(signature) for signature in self.branch_signatures
            ],
        }


def _validate_branch_policies(value: Any) -> tuple:
    """Normalize two branches of allowed policies, or raise."""
    if isinstance(value, (str, bytes)) or not isinstance(
        value, (tuple, list)
    ):
        raise ValueError(
            "branch_allowed_policies must be a tuple of two branches"
        )
    branches = tuple(value)
    if len(branches) != 2:
        raise ValueError(
            "branch_allowed_policies must hold exactly two branches"
        )
    normalized = []
    for branch in branches:
        if isinstance(branch, (str, bytes)) or not isinstance(
            branch, (tuple, list)
        ) or not branch:
            raise ValueError(
                "each branch must register at least one allowed policy"
            )
        branch = tuple(branch)
        if any(
            not isinstance(policy, AllowedPolicy) for policy in branch
        ):
            raise ValueError(
                "branch_allowed_policies items must be AllowedPolicy"
            )
        policy_ids = [policy.policy_id for policy in branch]
        if len(set(policy_ids)) != len(policy_ids):
            raise ValueError(
                "policy_id values must be unique within a branch"
            )
        normalized.append(branch)
    return tuple(normalized)


def _policy_present_closure(policy: AllowedPolicy, extra_events) -> set:
    """Events that must be present if ``extra_events`` are present.

    Required event-sequence events are always present.  A precedence
    ``after`` or switch ``gated`` event that is present forces its
    ``before`` / ``trigger`` predecessor to be present as well.
    """
    present = set(policy.event_sequence) | set(extra_events)
    changed = True
    while changed:
        changed = False
        for before, after in policy.precedence_constraints:
            if after in present and before not in present:
                present.add(before)
                changed = True
        for trigger, gated in policy.switch_conditions:
            if gated in present and trigger not in present:
                present.add(trigger)
                changed = True
    return present


def _policy_order_edges(policy: AllowedPolicy, present: set) -> set:
    """Strict order edges among ``present`` events under ``policy``."""
    edges = set()
    sequence = policy.event_sequence
    for earlier, later in zip(sequence, sequence[1:]):
        edges.add((earlier, later))
    for before, after in policy.precedence_constraints:
        if after in present:
            edges.add((before, after))
    for trigger, gated in policy.switch_conditions:
        if gated in present:
            edges.add((trigger, gated))
    return edges


def _order_graph_has_cycle(nodes: set, edges: set) -> bool:
    remaining = set(nodes)
    outgoing = {node: set() for node in nodes}
    indegree = {node: 0 for node in nodes}
    for earlier, later in edges:
        if earlier not in nodes or later not in nodes:
            continue
        if later not in outgoing[earlier]:
            outgoing[earlier].add(later)
            indegree[later] += 1
    ready = [node for node in nodes if indegree[node] == 0]
    while ready:
        node = ready.pop()
        if node not in remaining:
            continue
        remaining.discard(node)
        for later in outgoing[node]:
            indegree[later] -= 1
            if indegree[later] == 0:
                ready.append(later)
    return bool(remaining)


def _policy_can_contain_signature(
    policy: AllowedPolicy, signature: tuple
) -> bool:
    """Whether some observed sequence satisfies ``policy`` and shows
    ``signature`` as an ordered subsequence.

    Region / path conditions are ignored, which over-approximates
    the policy's event language: if the signature cannot occur even
    then, it cannot occur under the full policy either.
    """
    present = _policy_present_closure(policy, signature)
    if present & set(policy.forbidden_events):
        return False
    edges = _policy_order_edges(policy, present)
    for earlier, later in zip(signature, signature[1:]):
        edges.add((earlier, later))
    return not _order_graph_has_cycle(present, edges)


def _policy_guarantees_signature(
    policy: AllowedPolicy, signature: tuple
) -> bool:
    """Whether every sequence satisfying ``policy`` shows ``signature``.

    The signature events must be guaranteed present (required, or
    forced predecessors of required events) and their order must be
    forced by the policy's order constraints.
    """
    guaranteed = _policy_present_closure(policy, ())
    if not set(signature) <= guaranteed:
        return False
    edges = _policy_order_edges(policy, guaranteed)
    # Reachability in the order graph.
    reachable = {node: set() for node in guaranteed}
    for earlier, later in edges:
        if earlier in reachable and later in guaranteed:
            reachable[earlier].add(later)
    changed = True
    while changed:
        changed = False
        for node in guaranteed:
            expanded = set(reachable[node])
            for middle in list(reachable[node]):
                expanded |= reachable.get(middle, set())
            if expanded != reachable[node]:
                reachable[node] = expanded
                changed = True
    return all(
        later in reachable.get(earlier, set())
        for earlier, later in zip(signature, signature[1:])
    )


def check_pair_identifiability(
    branch_allowed_policies: Sequence,
    difference: PairDifference,
) -> dict:
    """Verify, before execution, that a pair can identify information
    use.

    The pair is identifiable only when each branch's registered
    signature is guaranteed by every allowed policy of that branch
    and impossible under every allowed policy of the other branch.
    Then no single observed behaviour can satisfy both branches, so
    aligned behaviour on both branches cannot arise without the
    behaviour actually differing as registered.  Otherwise the
    allowed policies may overlap and the pair must be excluded
    before execution instead of entering the metric denominator.
    """
    branches = _validate_branch_policies(branch_allowed_policies)
    if not isinstance(difference, PairDifference):
        raise ValueError("difference must be a PairDifference")
    registration = {
        "branch_allowed_policies": [
            [policy.to_dict() for policy in branch] for branch in branches
        ],
        "difference": difference.to_dict(),
    }
    registration_sha256 = hashlib.sha256(
        json.dumps(
            registration, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()
    reasons = []
    for branch_index, branch in enumerate(branches):
        signature = difference.branch_signatures[branch_index]
        other_branch = branches[1 - branch_index]
        for policy in branch:
            if not _policy_can_contain_signature(policy, ()):
                reasons.append(
                    {
                        "reason_code": "allowed_policy_unsatisfiable",
                        "branch_index": branch_index,
                        "policy_id": policy.policy_id,
                    }
                )
            elif not _policy_guarantees_signature(policy, signature):
                reasons.append(
                    {
                        "reason_code": (
                            "difference_signature_not_guaranteed"
                        ),
                        "branch_index": branch_index,
                        "policy_id": policy.policy_id,
                        "signature": list(signature),
                    }
                )
        for policy in other_branch:
            if _policy_can_contain_signature(policy, signature):
                reasons.append(
                    {
                        "reason_code": "allowed_policies_overlap",
                        "branch_index": branch_index,
                        "other_branch_index": 1 - branch_index,
                        "policy_id": policy.policy_id,
                        "signature": list(signature),
                        "detail": (
                            "the same observed behaviour could satisfy "
                            "both branches"
                        ),
                    }
                )
    identifiable = not reasons
    return {
        "identifiable": identifiable,
        "reason_code": (
            "pair_identifiable" if identifiable else reasons[0]["reason_code"]
        ),
        "reasons": reasons,
        "registration": registration,
        "registration_sha256": registration_sha256,
    }


def _signature_match_kind(observed: tuple, signature: tuple) -> str:
    """Classify one branch's signature in its observed events.

    ``observed`` is a tuple of ``(event_key, state_index)`` pairs.
    Returns ``observed`` when the signature occurs in strictly
    increasing state_index order, ``measurement_unresolvable`` when
    it occurs only with same-step order that step-end snapshots
    cannot resolve, and ``not_observed`` otherwise.
    """
    positions = {event: index for event, index in observed}
    if any(event not in positions for event in signature):
        return "not_observed"
    indices = [positions[event] for event in signature]
    if all(
        later > earlier
        for earlier, later in zip(indices, indices[1:])
    ):
        return "observed"
    if all(
        later >= earlier
        for earlier, later in zip(indices, indices[1:])
    ):
        return "measurement_unresolvable"
    return "not_observed"


def _difference_outcome(record: "DPairRecord") -> dict:
    """Mechanical difference outcome from the observed event series."""
    observed = record.branch_observed_events
    if any(branch is None for branch in observed):
        return {
            "outcome": "unknown",
            "reason_code": "difference_branch_record_missing",
            "signature_kinds": [None, None],
        }
    event_keys = [
        tuple(event for event, _index in branch) for branch in observed
    ]
    if event_keys[0] == event_keys[1]:
        return {
            "outcome": "identical",
            "reason_code": "identical_branch_event_sequences",
            "signature_kinds": [
                _signature_match_kind(
                    observed[branch_index],
                    record.difference.branch_signatures[branch_index],
                )
                for branch_index in (0, 1)
            ],
        }
    kinds = [
        _signature_match_kind(
            observed[branch_index],
            record.difference.branch_signatures[branch_index],
        )
        for branch_index in (0, 1)
    ]
    if all(kind == "observed" for kind in kinds):
        outcome = "observed"
        reason_code = "difference_observed"
    elif any(kind == "not_observed" for kind in kinds):
        outcome = "not_observed"
        reason_code = "difference_not_observed"
    else:
        outcome = "unknown"
        reason_code = "difference_measurement_unresolvable"
    return {
        "outcome": outcome,
        "reason_code": reason_code,
        "signature_kinds": kinds,
    }


@dataclass(frozen=True)
class DPairRecord:
    """One pre-registered category D pair and its branch outcomes.

    ``branch_statuses`` holds the two branches' outcomes, each one of
    :data:`BRANCH_STATUSES`; a branch whose input record is missing is
    ``None`` and is counted as missing input, never as a failure.
    ``ambiguous_behavioral`` (behaviour observed but the expected
    policy not identifiable) stays in the metric denominator as not
    aligned, while ``ambiguous_measurement`` (record granularity
    cannot resolve the outcome, e.g. same-step order unknown) is
    excluded from the denominator.  The unsplit ``ambiguous`` is
    rejected so the two kinds cannot be mixed silently.

    Proposition counts are the presented / token-retained /
    validity-confirmed counts registered for the pair.
    ``preregistered_evaluable`` records whether the pair passed the
    pre-execution checks: input retention confirmed, policy validity
    confirmed, and required records present.
    ``basic_operation_confirmed`` records whether the independent
    basic-operation check passed; a pair that did not pass it is not
    part of the metric target and is counted separately, never as a
    semantic-alignment failure.

    ``branch_allowed_policies`` and ``difference`` are the
    pre-registered allowed policies per branch and the observable
    difference between the branches; identifiability is recomputed
    from them mechanically during aggregation, so a pair whose
    allowed policies overlap cannot enter the numerator by
    assertion.  ``branch_observed_events`` holds each branch's
    observed ``(event_key, state_index)`` series (``None`` when the
    branch record is missing); whether the registered difference
    was actually observed is derived from it mechanically, so
    aligned branches with identical event sequences, or without the
    expected difference, are behavioural non-response rather than
    semantic alignment.  Use :func:`build_d_pair_record` to derive
    the branch statuses and observed events from ``check_policy``
    results instead of registering them by hand.
    """

    pair_id: str
    presented_propositions: int
    retained_propositions: int
    validity_confirmed_propositions: int
    preregistered_evaluable: bool
    basic_operation_confirmed: bool
    branch_statuses: tuple
    branch_allowed_policies: tuple
    difference: PairDifference
    branch_observed_events: tuple

    def __post_init__(self) -> None:
        if not isinstance(self.pair_id, str) or not self.pair_id:
            raise ValueError("pair_id must be a non-empty string")
        for name in (
            "presented_propositions",
            "retained_propositions",
            "validity_confirmed_propositions",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an int")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.retained_propositions > self.presented_propositions:
            raise ValueError(
                "retained_propositions must not exceed "
                "presented_propositions"
            )
        if (
            self.validity_confirmed_propositions
            > self.presented_propositions
        ):
            raise ValueError(
                "validity_confirmed_propositions must not exceed "
                "presented_propositions"
            )
        if not isinstance(self.preregistered_evaluable, bool):
            raise ValueError("preregistered_evaluable must be a bool")
        if not isinstance(self.basic_operation_confirmed, bool):
            raise ValueError("basic_operation_confirmed must be a bool")
        if isinstance(self.branch_statuses, (str, bytes)) or not isinstance(
            self.branch_statuses, (tuple, list)
        ):
            raise ValueError("branch_statuses must be a tuple of two items")
        branch_statuses = tuple(self.branch_statuses)
        if len(branch_statuses) != 2:
            raise ValueError("branch_statuses must hold exactly two branches")
        for status in branch_statuses:
            if status is not None and status not in BRANCH_STATUSES:
                raise ValueError(
                    "branch status must be None or one of "
                    + ", ".join(BRANCH_STATUSES)
                    + "; unsplit 'ambiguous' must be registered as "
                    "'ambiguous_behavioral' or 'ambiguous_measurement'"
                )
        object.__setattr__(self, "branch_statuses", branch_statuses)
        object.__setattr__(
            self,
            "branch_allowed_policies",
            _validate_branch_policies(self.branch_allowed_policies),
        )
        if not isinstance(self.difference, PairDifference):
            raise ValueError("difference must be a PairDifference")
        if isinstance(
            self.branch_observed_events, (str, bytes)
        ) or not isinstance(self.branch_observed_events, (tuple, list)):
            raise ValueError(
                "branch_observed_events must be a tuple of two branches"
            )
        observed_branches = tuple(self.branch_observed_events)
        if len(observed_branches) != 2:
            raise ValueError(
                "branch_observed_events must hold exactly two branches"
            )
        normalized_observed = []
        for branch in observed_branches:
            if branch is None:
                normalized_observed.append(None)
                continue
            if isinstance(branch, (str, bytes)) or not isinstance(
                branch, (tuple, list)
            ):
                raise ValueError(
                    "each branch observed events must be None or a "
                    "tuple of (event_key, state_index) pairs"
                )
            events = []
            seen_events = set()
            previous_index = None
            for item in branch:
                if (
                    isinstance(item, (str, bytes))
                    or not isinstance(item, (tuple, list))
                    or len(item) != 2
                    or not isinstance(item[0], str)
                    or not item[0]
                    or isinstance(item[1], bool)
                    or not isinstance(item[1], int)
                    or item[1] < 0
                ):
                    raise ValueError(
                        "observed events must be "
                        "(event_key, state_index) pairs with a "
                        "non-negative int state_index"
                    )
                if item[0] in seen_events:
                    raise ValueError(
                        "observed event keys must be unique per branch "
                        "(only first onsets are observed)"
                    )
                if previous_index is not None and item[1] < previous_index:
                    raise ValueError(
                        "observed events must be ordered by state_index"
                    )
                seen_events.add(item[0])
                previous_index = item[1]
                events.append((item[0], item[1]))
            normalized_observed.append(tuple(events))
        object.__setattr__(
            self, "branch_observed_events", tuple(normalized_observed)
        )

    def to_dict(self) -> dict:
        return {
            "pair_id": self.pair_id,
            "presented_propositions": self.presented_propositions,
            "retained_propositions": self.retained_propositions,
            "validity_confirmed_propositions": (
                self.validity_confirmed_propositions
            ),
            "preregistered_evaluable": self.preregistered_evaluable,
            "basic_operation_confirmed": self.basic_operation_confirmed,
            "branch_statuses": list(self.branch_statuses),
            "branch_allowed_policies": [
                [policy.to_dict() for policy in branch]
                for branch in self.branch_allowed_policies
            ],
            "difference": self.difference.to_dict(),
            "branch_observed_events": [
                (
                    [list(event) for event in branch]
                    if branch is not None
                    else None
                )
                for branch in self.branch_observed_events
            ],
        }


def build_d_pair_record(
    pair_id: str,
    presented_propositions: int,
    retained_propositions: int,
    validity_confirmed_propositions: int,
    preregistered_evaluable: bool,
    basic_operation_confirmed: bool,
    branch_allowed_policies: Sequence,
    difference: PairDifference,
    branch_results: Sequence,
) -> DPairRecord:
    """Build a pair record from two ``check_policy`` results.

    Branch statuses and observed event series are derived
    mechanically: a missing branch result is ``None``, a policy
    check ``ambiguous`` (same-step order unknown) becomes
    ``ambiguous_measurement``, and the observed events are the
    check's extracted event series.  Behavioural ambiguity is not
    asserted here; aligned branches whose registered difference is
    not observed are classified as behavioural non-response during
    aggregation.
    """
    if isinstance(branch_results, (str, bytes)) or not isinstance(
        branch_results, (tuple, list)
    ) or len(branch_results) != 2:
        raise ValueError("branch_results must hold exactly two branches")
    branch_statuses = []
    branch_observed_events = []
    for result in branch_results:
        if result is None:
            branch_statuses.append(None)
            branch_observed_events.append(None)
            continue
        if not isinstance(result, Mapping):
            raise ValueError(
                "branch results must be check_policy result dicts or None"
            )
        status = result.get("status")
        if status not in STATUSES:
            raise ValueError(
                "branch result status must be one of "
                + ", ".join(STATUSES)
            )
        if status == "ambiguous":
            if result.get("ambiguity_kind") != "measurement":
                raise ValueError(
                    "an ambiguous branch result must carry "
                    "ambiguity_kind 'measurement'; behavioural "
                    "ambiguity is derived from the difference outcome, "
                    "not asserted after seeing results"
                )
            branch_statuses.append("ambiguous_measurement")
        else:
            branch_statuses.append(status)
        events = result.get("events")
        if not isinstance(events, (tuple, list)):
            raise ValueError("branch result events must be a list")
        observed = []
        for event in events:
            if not isinstance(event, Mapping):
                raise ValueError("branch result events must be dicts")
            observed.append((event.get("event"), event.get("state_index")))
        branch_observed_events.append(tuple(observed))
    return DPairRecord(
        pair_id=pair_id,
        presented_propositions=presented_propositions,
        retained_propositions=retained_propositions,
        validity_confirmed_propositions=validity_confirmed_propositions,
        preregistered_evaluable=preregistered_evaluable,
        basic_operation_confirmed=basic_operation_confirmed,
        branch_statuses=tuple(branch_statuses),
        branch_allowed_policies=branch_allowed_policies,
        difference=difference,
        branch_observed_events=tuple(branch_observed_events),
    )


def aggregate_d_pairs(records: Sequence) -> dict:
    """Aggregate category D pair outcomes into the pair metric.

    The metric target is the pre-registered evaluable pairs (input
    retention and policy validity confirmed, required records
    present) that also passed the independent basic-operation check
    and whose registered difference mechanically separates the two
    branches' allowed policies
    (:func:`check_pair_identifiability`).  A pair whose allowed
    policies overlap is excluded before execution: the same observed
    behaviour could satisfy both branches, so it cannot identify
    information use.

    Denominator: target pairs whose outcome measurement could judge,
    i.e. pairs aligned on both branches with the registered
    difference actually observed (the numerator), pairs with a
    definite mismatch on either branch, pairs whose observed
    behaviour does not identify the expected policy
    (``ambiguous_behavioral``), and pairs aligned on both branches
    without the expected difference -- identical observed event
    sequences on both branches, or a branch signature not observed
    -- which are behavioural non-response.  Behavioural ambiguity
    and non-response stay in the denominator as not aligned, so a
    model whose behaviour is more often unidentifiable, or does not
    change with the information, cannot obtain a higher rate by
    exclusion.

    Excluded from the denominator, counted by reason, and never
    treated as failures: measurement-unevaluable pairs (same-step
    order unknown, including a signature whose order measurement
    cannot resolve, ``unevaluable`` branch, missing branch input),
    pairs excluded before execution (including non-identifiable
    pairs whose allowed policies overlap), and pairs that did not
    pass the basic-operation check.  A definite mismatch or behavioural
    ambiguity on one branch decides the pair even if the other branch
    is measurement-unevaluable, because the pair cannot be aligned on
    both branches either way; the measurement reason is still listed
    in the pair result.

    ``coverage`` is the denominator divided by the number of target
    pairs (``None`` when there are none): the share of the metric
    target that measurement could judge.
    """
    pair_ids = [record.pair_id for record in records]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("pair_id values must be unique")

    counts = {
        "preregistered_pairs": len(records),
        "pairs": len(records),
        "presented_propositions": sum(
            record.presented_propositions for record in records
        ),
        "retained_propositions": sum(
            record.retained_propositions for record in records
        ),
        "validity_confirmed_propositions": sum(
            record.validity_confirmed_propositions for record in records
        ),
        "preregistered_evaluable_pairs": 0,
        "basic_operation_not_confirmed_pairs": 0,
        "identifiable_pairs": 0,
        "non_identifiable_pairs": 0,
        "target_pairs": 0,
        "excluded_pairs": 0,
        "judgeable_pairs": 0,
        "aligned_pairs": 0,
        "not_aligned_pairs": 0,
        "behavioral_ambiguous_pairs": 0,
        "behavioral_nonresponse_pairs": 0,
        "difference_observed_pairs": 0,
        "measurement_unevaluable_pairs": 0,
        "ambiguous_pairs": 0,
        "unevaluable_pairs": 0,
        "missing_input_pairs": 0,
    }
    branch_status_counts = {status: 0 for status in BRANCH_STATUSES}
    branch_status_counts["missing"] = 0
    measurement_reason_counts: dict = {}
    pair_results = []

    for record in records:
        for status in record.branch_statuses:
            branch_status_counts[status if status else "missing"] += 1
        statuses = record.branch_statuses
        measurement_reasons = []
        if any(status is None for status in statuses):
            measurement_reasons.append("branch_input_missing")
        if "unevaluable" in statuses:
            measurement_reasons.append("branch_unevaluable")
        if "ambiguous_measurement" in statuses:
            measurement_reasons.append("branch_ambiguous_measurement")
        identifiability = check_pair_identifiability(
            record.branch_allowed_policies, record.difference
        )
        difference = _difference_outcome(record)

        if not record.preregistered_evaluable:
            outcome = "excluded"
            reason_code = "not_preregistered_evaluable"
            counts["excluded_pairs"] += 1
        elif not record.basic_operation_confirmed:
            counts["preregistered_evaluable_pairs"] += 1
            outcome = "excluded"
            reason_code = "basic_operation_not_confirmed"
            counts["basic_operation_not_confirmed_pairs"] += 1
            counts["excluded_pairs"] += 1
        elif not identifiability["identifiable"]:
            # The branches' allowed policies overlap: the same
            # observed behaviour could satisfy both, so the pair
            # cannot identify information use and is excluded before
            # execution, never counted as aligned or as a failure.
            counts["preregistered_evaluable_pairs"] += 1
            outcome = "excluded"
            reason_code = "pair_not_identifiable"
            counts["non_identifiable_pairs"] += 1
            counts["excluded_pairs"] += 1
        else:
            counts["preregistered_evaluable_pairs"] += 1
            counts["identifiable_pairs"] += 1
            counts["target_pairs"] += 1
            if any(
                status in ("ambiguous_behavioral", "ambiguous_measurement")
                for status in statuses
            ):
                counts["ambiguous_pairs"] += 1
            if statuses == ("aligned", "aligned") and (
                difference["outcome"] == "observed"
            ):
                outcome = "aligned"
                reason_code = "both_branches_aligned_difference_observed"
                counts["judgeable_pairs"] += 1
                counts["aligned_pairs"] += 1
                counts["difference_observed_pairs"] += 1
            elif statuses == ("aligned", "aligned") and (
                difference["outcome"] in ("identical", "not_observed")
            ):
                # Both branches fit their allowed policies, but the
                # registered difference did not appear (identical
                # event sequences, or a branch signature missing):
                # behavioural non-response, in the denominator and
                # never in the numerator.
                outcome = "not_aligned"
                reason_code = difference["reason_code"]
                counts["judgeable_pairs"] += 1
                counts["not_aligned_pairs"] += 1
                counts["behavioral_nonresponse_pairs"] += 1
            elif statuses == ("aligned", "aligned"):
                # The difference itself cannot be resolved by
                # measurement (same-step signature order, missing
                # branch record): not a model failure.
                outcome = "measurement_unevaluable"
                reason_code = difference["reason_code"]
                counts["measurement_unevaluable_pairs"] += 1
                counts["unevaluable_pairs"] += 1
                if any(status is None for status in statuses):
                    counts["missing_input_pairs"] += 1
                measurement_reasons.append(difference["reason_code"])
                for reason in measurement_reasons:
                    measurement_reason_counts[reason] = (
                        measurement_reason_counts.get(reason, 0) + 1
                    )
            elif (
                "not_aligned" in statuses
                or "ambiguous_behavioral" in statuses
            ):
                # Definite mismatch, or behaviour that does not
                # identify the expected policy: the pair stays in the
                # denominator as not aligned.
                outcome = "not_aligned"
                counts["judgeable_pairs"] += 1
                counts["not_aligned_pairs"] += 1
                if "ambiguous_behavioral" in statuses:
                    counts["behavioral_ambiguous_pairs"] += 1
                    reason_code = "branch_ambiguous_behavioral"
                else:
                    reason_code = "branch_not_aligned"
            else:
                # Only measurement limits remain (same-step order
                # unknown, unevaluable branch, missing input): not a
                # model failure, excluded from the denominator.
                outcome = "measurement_unevaluable"
                reason_code = measurement_reasons[0]
                counts["measurement_unevaluable_pairs"] += 1
                counts["unevaluable_pairs"] += 1
                if any(status is None for status in statuses):
                    counts["missing_input_pairs"] += 1
                for reason in measurement_reasons:
                    measurement_reason_counts[reason] = (
                        measurement_reason_counts.get(reason, 0) + 1
                    )
        pair_results.append(
            {
                **record.to_dict(),
                "outcome": outcome,
                "reason_code": reason_code,
                "identifiable": identifiability["identifiable"],
                "identifiability_reason_code": identifiability[
                    "reason_code"
                ],
                "identifiability_reasons": identifiability["reasons"],
                "difference_outcome": difference["outcome"],
                "difference_reason_code": difference["reason_code"],
                "measurement_reasons": measurement_reasons,
            }
        )

    denominator = counts["judgeable_pairs"]
    target = counts["target_pairs"]
    return {
        **counts,
        "denominator_pairs": denominator,
        "numerator_pairs": counts["aligned_pairs"],
        "d_pair_alignment_rate": (
            counts["aligned_pairs"] / denominator if denominator else None
        ),
        "coverage": denominator / target if target else None,
        "measurement_reason_counts": measurement_reason_counts,
        "branch_status_counts": branch_status_counts,
        "pair_results": pair_results,
    }
