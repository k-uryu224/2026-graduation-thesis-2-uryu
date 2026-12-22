"""Candidate-crossing target-selection event detection for category C.

Category C information resolves a referring expression to a target or goal
ID.  This module measures which candidate the end effector (EEF) first
selects, using only the environment-step snapshot series produced by
``research.reasoning_transfer.recording.env_events.extract_snapshot_series``.
It does not use native actions, policy-call counts, contact, grasping, or
task success, so the same rule applies to SmolVLA, pi0.5, and X-VLA.

Operational definition
----------------------
The first entry of the observation window is a baseline and never counts
toward a selection.  A candidate is *armed* once it has been observed
outside ``approach_distance_m``; a candidate that is already inside that
distance at the baseline and never leaves it cannot be selected, because
initial proximity alone does not show a selection action.  A candidate
*qualifies* at an entry when it is armed, its EEF distance is within
``approach_distance_m``, and every other candidate is at least
``separation_margin_m`` farther away.  The first candidate to qualify for
``sustain_steps`` consecutive entries is the selected target; the event
``state_index`` is the first entry of that run.

If the closest candidate is inside the approach distance but is not
separated from the next candidate by the margin (including two candidates
qualifying at once) for ``sustain_steps`` consecutive entries, that period
is recorded as sustained ambiguity.  Sustained initial proximity without
leaving the approach zone is recorded the same way.  Ambiguity does not end
the search: a later sustained separated approach is still the first
identifiable selection, with the earlier ambiguity kept in ``details``.
Only when no selection occurs in the window is the result ``ambiguous``.
A qualifying or ambiguous run that is still
incomplete when the observation window ends is ``ambiguous`` rather than
guessed.  Brief entries into the approach zone that do not sustain are a
transient pass and yield ``not_detected`` when nothing else happens.

Missing EEF or candidate positions, candidate inconsistencies, duplicated
entity IDs, state-index gaps, and incomplete observation windows yield
``unevaluable``.  Values are never estimated, and ``unevaluable`` /
``ambiguous`` must not be counted as semantic-alignment failures.

All parameters are required and have no defaults: thresholds are research
choices that must be registered before results are seen.  The result
carries the parameters and their SHA-256 so a registered parameter set can
be identified exactly.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

__all__ = ["SelectionParams", "candidate_distance_series", "detect_selection"]

STATUSES = ("selected", "ambiguous", "unevaluable", "not_detected")


@dataclass(frozen=True)
class SelectionParams:
    """Pre-registered parameters for candidate-crossing selection.

    Every field is required; there are no defaults.  ``candidate_ids`` is
    the registered candidate set (at least two distinct IDs for a valid
    evaluation; inconsistencies are reported as ``unevaluable`` by
    :func:`detect_selection` rather than raised, so they can be counted).
    ``observation_end_state_index`` may be ``None`` to observe through the
    end of the series, but the field itself must be supplied.
    """

    candidate_ids: tuple
    approach_distance_m: float
    separation_margin_m: float
    sustain_steps: int
    observation_start_state_index: int
    observation_end_state_index: Optional[int]

    def __post_init__(self) -> None:
        if isinstance(self.candidate_ids, (str, bytes)) or not isinstance(
            self.candidate_ids, (tuple, list)
        ):
            raise ValueError("candidate_ids must be a tuple or list of strings")
        object.__setattr__(self, "candidate_ids", tuple(self.candidate_ids))
        for name in ("approach_distance_m", "separation_margin_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if float(self.approach_distance_m) <= 0:
            raise ValueError("approach_distance_m must be positive")
        if float(self.separation_margin_m) < 0:
            raise ValueError("separation_margin_m must be non-negative")
        if (
            isinstance(self.sustain_steps, bool)
            or not isinstance(self.sustain_steps, int)
            or self.sustain_steps < 1
        ):
            raise ValueError("sustain_steps must be a positive int")
        if (
            isinstance(self.observation_start_state_index, bool)
            or not isinstance(self.observation_start_state_index, int)
            or self.observation_start_state_index < 0
        ):
            raise ValueError(
                "observation_start_state_index must be a non-negative int"
            )
        end = self.observation_end_state_index
        if end is not None and (
            isinstance(end, bool)
            or not isinstance(end, int)
            or end < self.observation_start_state_index
        ):
            raise ValueError(
                "observation_end_state_index must be None or an int >= "
                "observation_start_state_index"
            )

    def to_dict(self) -> dict:
        return {
            "candidate_ids": list(self.candidate_ids),
            "approach_distance_m": float(self.approach_distance_m),
            "separation_margin_m": float(self.separation_margin_m),
            "sustain_steps": int(self.sustain_steps),
            "observation_start_state_index": int(
                self.observation_start_state_index
            ),
            "observation_end_state_index": self.observation_end_state_index,
        }

    def sha256(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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


def _distance(a: list, b: list) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _entry_distances(entry: Any, candidate_ids: Sequence) -> tuple:
    """Return (state_index, {candidate_id: distance|None}, error|None)."""
    if not isinstance(entry, Mapping):
        return None, {}, "series entry is not a mapping"
    state_index = entry.get("state_index")
    if isinstance(state_index, bool) or not isinstance(state_index, int):
        return None, {}, "series entry has no integer state_index"
    snapshot = entry.get("snapshot")
    if not isinstance(snapshot, Mapping):
        return state_index, {cid: None for cid in candidate_ids}, (
            "snapshot missing"
        )
    eef = snapshot.get("eef")
    eef_position = _vec3(eef.get("position")) if isinstance(eef, Mapping) else None
    entities = snapshot.get("entities")
    positions: dict = {}
    if isinstance(entities, (list, tuple)):
        for entity in entities:
            if not isinstance(entity, Mapping):
                continue
            entity_id = entity.get("id")
            if not isinstance(entity_id, str):
                continue
            if entity_id in positions:
                return state_index, {cid: None for cid in candidate_ids}, (
                    f"duplicate entity id in snapshot: {entity_id}"
                )
            positions[entity_id] = _vec3(entity.get("position"))
    distances = {}
    for cid in candidate_ids:
        position = positions.get(cid)
        if eef_position is None or position is None:
            distances[cid] = None
        else:
            distances[cid] = _distance(eef_position, position)
    return state_index, distances, None


def candidate_distance_series(series: Sequence, candidate_ids: Sequence) -> dict:
    """EEF distance per candidate over the whole snapshot series.

    Returns ``{"state_indices": [...], "distances_m": {id: [float|None]}}``
    aligned by position.  Missing positions stay ``None``; nothing is
    estimated.
    """
    state_indices = []
    distances = {cid: [] for cid in candidate_ids}
    for entry in series:
        state_index, entry_distances, _error = _entry_distances(
            entry, candidate_ids
        )
        state_indices.append(state_index)
        for cid in candidate_ids:
            distances[cid].append(entry_distances.get(cid))
    return {"state_indices": state_indices, "distances_m": distances}


def _result(params: SelectionParams, status: str, reason_code: str,
            reason: str, observed_indices: list, distances: dict,
            selected_id: Optional[str] = None,
            state_index: Optional[int] = None,
            confirmed_state_index: Optional[int] = None,
            details: Optional[dict] = None) -> dict:
    return {
        "status": status,
        "selected_id": selected_id,
        "state_index": state_index,
        "confirmed_state_index": confirmed_state_index,
        "reason_code": reason_code,
        "reason": reason,
        "candidate_ids": list(params.candidate_ids),
        "observed_state_indices": list(observed_indices),
        "distances_m": {cid: list(values) for cid, values in distances.items()},
        "details": details or {},
        "params": params.to_dict(),
        "params_sha256": params.sha256(),
    }


def detect_selection(series: Sequence, params: SelectionParams) -> dict:
    """Detect the first sustained candidate-directed approach.

    ``series`` is the environment-step snapshot series from
    ``extract_snapshot_series`` (entries with ``state_index`` and
    ``snapshot``).  The returned dict has ``status`` in
    ``selected`` / ``ambiguous`` / ``unevaluable`` / ``not_detected``,
    ``selected_id``, event ``state_index`` (run onset),
    ``confirmed_state_index`` (entry where the sustain completed),
    ``reason_code``, per-candidate ``distances_m`` over the observation
    window, and the registered ``params`` with ``params_sha256``.
    """
    candidate_ids = list(params.candidate_ids)
    empty_distances = {cid: [] for cid in candidate_ids}

    def unevaluable(code: str, reason: str, indices=None, distances=None,
                    details=None) -> dict:
        return _result(
            params, "unevaluable", code, reason,
            indices or [], distances or empty_distances, details=details,
        )

    # Candidate-set consistency is an evaluation outcome, not an exception,
    # so inconsistent registrations can be counted as unevaluable.
    if len(candidate_ids) < 2:
        return unevaluable(
            "candidate_set_too_small",
            "at least two candidates are required to identify a selection",
        )
    if any(not isinstance(cid, str) or not cid for cid in candidate_ids):
        return unevaluable(
            "candidate_id_invalid",
            "candidate ids must be non-empty strings",
        )
    if len(set(candidate_ids)) != len(candidate_ids):
        return unevaluable(
            "candidate_id_duplicated",
            "candidate ids must be distinct",
        )
    if not series:
        return unevaluable("series_empty", "snapshot series is empty")

    start = params.observation_start_state_index
    end = params.observation_end_state_index
    window = []
    for entry in series:
        state_index, distances, error = _entry_distances(entry, candidate_ids)
        if state_index is None:
            return unevaluable(
                "series_entry_invalid", error or "invalid series entry"
            )
        if state_index < start:
            continue
        if end is not None and state_index > end:
            continue
        window.append((state_index, distances, error))

    if not window:
        return unevaluable(
            "observation_window_empty",
            "no snapshot entries inside the observation window",
        )
    indices = [item[0] for item in window]
    distances_by_candidate = {
        cid: [item[1].get(cid) for item in window] for cid in candidate_ids
    }
    if indices[0] != start:
        return unevaluable(
            "observation_window_start_missing",
            "the registered window start state_index is not in the series",
            indices, distances_by_candidate,
        )
    if len(set(indices)) != len(indices) or indices != sorted(indices):
        return unevaluable(
            "state_index_not_increasing",
            "state_index values must be strictly increasing",
            indices, distances_by_candidate,
        )

    approach = float(params.approach_distance_m)
    margin = float(params.separation_margin_m)
    sustain = params.sustain_steps

    armed = {cid: False for cid in candidate_ids}
    initial_inside = set()
    transient = set()
    # Current runs: (kind, key, onset_state_index, length)
    # kind "selected": key is candidate id; kind "ambiguous": key is a
    # reason code.  Only one run can be active at a time because the
    # per-entry classification below is mutually exclusive.
    run_kind: Optional[str] = None
    run_key: Optional[str] = None
    run_onset: Optional[int] = None
    run_length = 0
    run_candidates: list = []
    # First sustained ambiguity, kept while the search for an identifiable
    # selection continues; reported only if no selection occurs.
    prior_ambiguous: Optional[dict] = None

    def finish_run_if_complete(state_index: int) -> Optional[dict]:
        nonlocal prior_ambiguous
        if run_length < sustain:
            return None
        if run_kind == "selected":
            details = {
                "initial_proximity_candidate_ids": sorted(initial_inside),
                "transient_candidate_ids": sorted(transient),
            }
            if prior_ambiguous is not None:
                details["prior_ambiguous"] = prior_ambiguous
            return _result(
                params, "selected", "sustained_separated_approach",
                "candidate entered the approach distance, stayed separated "
                "from every other candidate, and sustained the approach",
                indices, distances_by_candidate,
                selected_id=run_key, state_index=run_onset,
                confirmed_state_index=state_index,
                details=details,
            )
        if prior_ambiguous is None:
            prior_ambiguous = {
                "reason_code": str(run_key),
                "state_index": run_onset,
                "confirmed_state_index": state_index,
                "ambiguous_candidate_ids": list(run_candidates),
            }
        return None

    for position, (state_index, distances, error) in enumerate(window):
        if position > 0 and state_index != indices[position - 1] + 1:
            return unevaluable(
                "state_index_gap",
                "missing environment steps inside the observation window "
                "could hide the first selection",
                indices, distances_by_candidate,
            )
        if error is not None:
            return unevaluable(
                "snapshot_invalid", error, indices, distances_by_candidate
            )
        missing = [cid for cid in candidate_ids if distances.get(cid) is None]
        if missing:
            return unevaluable(
                "position_missing",
                "EEF or candidate position unavailable; not estimated",
                indices, distances_by_candidate,
                details={"missing_candidate_ids": missing,
                         "state_index": state_index},
            )

        if position == 0:
            # Baseline: arms candidates observed outside the approach
            # distance; inside candidates are initial proximity only.
            for cid in candidate_ids:
                if distances[cid] > approach:
                    armed[cid] = True
                else:
                    initial_inside.add(cid)
            continue

        inside = [cid for cid in candidate_ids if distances[cid] <= approach]
        qualifying = [
            cid for cid in inside
            if armed[cid]
            and all(
                distances[other] >= distances[cid] + margin
                for other in candidate_ids if other != cid
            )
        ]

        if len(qualifying) == 1:
            kind, key, involved = "selected", qualifying[0], qualifying
        elif len(qualifying) > 1:
            kind, key, involved = (
                "ambiguous", "simultaneous_approach", sorted(qualifying),
            )
        elif inside:
            closest = min(inside, key=lambda cid: distances[cid])
            separated = all(
                distances[other] >= distances[closest] + margin
                for other in candidate_ids if other != closest
            )
            if separated and not armed[closest]:
                kind, key, involved = (
                    "ambiguous", "initial_proximity_only", [closest],
                )
            elif separated:
                # Armed and separated but not qualifying cannot happen:
                # armed + inside + separated is exactly qualifying.
                kind, key, involved = "selected", closest, [closest]
            else:
                involved = sorted(
                    cid for cid in candidate_ids
                    if distances[cid] < distances[closest] + margin
                )
                if len([cid for cid in involved if cid in inside]) > 1:
                    code = "simultaneous_approach"
                else:
                    code = "within_separation_margin"
                kind, key = "ambiguous", code
        else:
            kind, key, involved = None, None, []

        if kind is None:
            if run_kind == "selected" and run_key is not None:
                transient.add(run_key)
            run_kind, run_key, run_onset, run_length = None, None, None, 0
            run_candidates = []
        elif kind == run_kind and (kind == "ambiguous" or key == run_key):
            # Ambiguity reasons may change while the ambiguity itself
            # persists; the sustain run continues and keeps the latest
            # reason code.
            run_length += 1
            run_key = key
            run_candidates = involved
        else:
            if run_kind == "selected" and run_key is not None:
                transient.add(run_key)
            run_kind, run_key = kind, key
            run_onset, run_length = state_index, 1
            run_candidates = involved

        completed = finish_run_if_complete(state_index)
        if completed is not None:
            return completed

        # Arming updates after classification: a candidate observed
        # outside the approach distance can be selected by a later entry.
        for cid in candidate_ids:
            if distances[cid] > approach:
                armed[cid] = True

    if end is not None and indices[-1] < end:
        return unevaluable(
            "observation_window_incomplete",
            "the series ends before the registered observation window end",
            indices, distances_by_candidate,
        )
    if prior_ambiguous is not None and run_kind != "selected":
        return _result(
            params, "ambiguous", prior_ambiguous["reason_code"],
            "the closest candidate could not be separated from the other "
            "candidates, or was only initially proximate, for the "
            "registered sustain duration, and no identifiable selection "
            "followed inside the observation window",
            indices, distances_by_candidate,
            state_index=prior_ambiguous["state_index"],
            confirmed_state_index=prior_ambiguous["confirmed_state_index"],
            details={
                "ambiguous_candidate_ids":
                    prior_ambiguous["ambiguous_candidate_ids"],
                "initial_proximity_candidate_ids": sorted(initial_inside),
                "transient_candidate_ids": sorted(transient),
            },
        )
    if run_kind is not None and run_length > 0:
        # A run was in progress when observation ended; do not guess
        # whether it would have sustained.
        if run_kind == "selected":
            code = "sustain_incomplete_at_window_end"
            involved = [str(run_key)]
        else:
            code = str(run_key)
            involved = list(run_candidates)
        return _result(
            params, "ambiguous", code,
            "an approach run was still incomplete when the observation "
            "window ended",
            indices, distances_by_candidate,
            state_index=run_onset, confirmed_state_index=None,
            details={
                "ambiguous_candidate_ids": involved,
                "initial_proximity_candidate_ids": sorted(initial_inside),
                "transient_candidate_ids": sorted(transient),
                "run_length": run_length,
            },
        )
    return _result(
        params, "not_detected", "no_sustained_approach",
        "no candidate sustained a separated approach inside the "
        "observation window",
        indices, distances_by_candidate,
        details={
            "initial_proximity_candidate_ids": sorted(initial_inside),
            "transient_candidate_ids": sorted(transient),
        },
    )
