"""Boundary tests for candidate-crossing selection event detection.

Synthetic snapshot series only: no VLA, LIBERO, torch, or numpy.  The EEF
moves on the x axis and candidates sit at fixed positions, so distances are
exact and each boundary (initial proximity, simultaneous approach,
separation margin, transient pass, missing position, candidate
inconsistency) is isolated.
"""

import unittest

from research.reasoning_transfer.evaluation.selection_event import (
    SelectionParams,
    candidate_distance_series,
    detect_selection,
)


def snapshot(eef_x, positions):
    """positions: {candidate_id: x or None}; EEF at (eef_x, 0, 0)."""
    entities = []
    for cid, x in positions.items():
        entities.append({
            "id": cid,
            "kind": "object",
            "position": None if x is None else [x, 0.0, 0.0],
        })
    return {
        "entities": entities,
        "eef": {"position": None if eef_x is None else [eef_x, 0.0, 0.0]},
    }


def series(eef_xs, positions):
    return [
        {"state_index": index, "snapshot": snapshot(eef_x, positions)}
        for index, eef_x in enumerate(eef_xs)
    ]


def params(**overrides):
    raw = dict(
        candidate_ids=("a", "b"),
        approach_distance_m=0.30,
        separation_margin_m=0.10,
        sustain_steps=3,
        observation_start_state_index=0,
        observation_end_state_index=None,
    )
    raw.update(overrides)
    return SelectionParams(**raw)


# a at x=1.0, b at x=2.0.  EEF starts at 0 (both outside approach).
AB = {"a": 1.0, "b": 2.0}


class SelectionEventTests(unittest.TestCase):
    def test_sustained_single_candidate_selected(self):
        # EEF enters a's approach zone at index 2 and stays, separated.
        result = detect_selection(
            series([0.0, 0.5, 0.75, 0.8, 0.85], AB), params()
        )
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_id"], "a")
        self.assertEqual(result["state_index"], 2)
        self.assertEqual(result["confirmed_state_index"], 4)
        self.assertEqual(result["reason_code"],
                         "sustained_separated_approach")
        self.assertEqual(result["observed_state_indices"], [0, 1, 2, 3, 4])
        self.assertAlmostEqual(result["distances_m"]["a"][2], 0.25)
        self.assertEqual(len(result["params_sha256"]), 64)

    def test_initial_proximity_only_is_ambiguous(self):
        # EEF starts already next to a and never leaves: no selection act.
        result = detect_selection(
            series([0.8, 0.8, 0.82, 0.85], AB), params()
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["reason_code"], "initial_proximity_only")
        self.assertIsNone(result["selected_id"])
        self.assertEqual(result["details"]["ambiguous_candidate_ids"], ["a"])

    def test_initial_proximity_then_leave_and_reenter_selected(self):
        result = detect_selection(
            series([0.8, 0.4, 0.75, 0.8, 0.85], AB), params()
        )
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_id"], "a")
        self.assertEqual(result["state_index"], 2)
        self.assertEqual(
            result["details"]["initial_proximity_candidate_ids"], ["a"]
        )

    def test_simultaneous_approach_is_ambiguous(self):
        # a at 1.0, b at 1.2: EEF at 1.1 is inside both approach zones
        # with no separation.
        result = detect_selection(
            series([0.0, 0.6, 1.1, 1.1, 1.1], {"a": 1.0, "b": 1.2}),
            params(),
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["reason_code"], "simultaneous_approach")
        self.assertEqual(
            result["details"]["ambiguous_candidate_ids"], ["a", "b"]
        )

    def test_within_separation_margin_is_ambiguous(self):
        # a at 1.0, b at 1.45: EEF at 0.95 is inside a's zone only, but b
        # is 0.50 away versus a 0.05 -- separated.  Move b to 1.30: b is
        # 0.35 away, within margin of a's 0.05?  0.35 >= 0.05 + 0.10, so
        # still separated.  Use margin 0.40 to force the margin case.
        result = detect_selection(
            series([0.0, 0.5, 0.95, 0.95, 0.95], {"a": 1.0, "b": 1.30}),
            params(separation_margin_m=0.40),
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(result["reason_code"], "within_separation_margin")
        self.assertEqual(
            result["details"]["ambiguous_candidate_ids"], ["a", "b"]
        )

    def test_short_pass_is_not_detected(self):
        # EEF passes through a's zone for one entry, then leaves.
        result = detect_selection(
            series([0.0, 0.5, 0.8, 0.4, 0.0], AB), params()
        )
        self.assertEqual(result["status"], "not_detected")
        self.assertEqual(result["reason_code"], "no_sustained_approach")
        self.assertEqual(result["details"]["transient_candidate_ids"], ["a"])

    def test_no_approach_is_not_detected(self):
        result = detect_selection(series([0.0, 0.1, 0.2], AB), params())
        self.assertEqual(result["status"], "not_detected")
        self.assertEqual(result["details"]["transient_candidate_ids"], [])

    def test_missing_position_is_unevaluable(self):
        broken = series([0.0, 0.5, 0.75, 0.8, 0.85], AB)
        broken[2]["snapshot"] = snapshot(0.75, {"a": None, "b": 2.0})
        result = detect_selection(broken, params())
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(result["reason_code"], "position_missing")
        self.assertEqual(
            result["details"]["missing_candidate_ids"], ["a"]
        )
        self.assertIsNone(result["distances_m"]["a"][2])

    def test_missing_eef_is_unevaluable(self):
        broken = series([0.0, 0.5, 0.75], AB)
        broken[1]["snapshot"] = snapshot(None, AB)
        result = detect_selection(broken, params())
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(result["reason_code"], "position_missing")

    def test_candidate_inconsistencies_are_unevaluable(self):
        good_series = series([0.0, 0.5, 0.75, 0.8, 0.85], AB)
        cases = [
            (params(candidate_ids=("a",)), "candidate_set_too_small"),
            (params(candidate_ids=("a", "a")), "candidate_id_duplicated"),
            (params(candidate_ids=("a", "")), "candidate_id_invalid"),
            (params(candidate_ids=("a", "missing")), "position_missing"),
        ]
        for candidate_params, code in cases:
            with self.subTest(code=code):
                result = detect_selection(good_series, candidate_params)
                self.assertEqual(result["status"], "unevaluable")
                self.assertEqual(result["reason_code"], code)
                self.assertIsNone(result["selected_id"])

    def test_transient_simultaneous_then_sustained_selection(self):
        # Brief simultaneous proximity, then a separates and sustains.
        result = detect_selection(
            series(
                [0.0, 1.1, 0.8, 0.82, 0.85],
                {"a": 1.0, "b": 1.2},
            ),
            params(),
        )
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_id"], "a")
        self.assertEqual(result["state_index"], 2)

    def test_sustained_initial_proximity_then_later_selection(self):
        # EEF starts next to a for the full sustain duration, then moves
        # to b and sustains there: the identifiable selection is b, with
        # the earlier ambiguity preserved in details.
        result = detect_selection(
            series([0.8, 0.8, 0.82, 0.85, 1.5, 1.8, 1.82, 1.85], AB),
            params(),
        )
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_id"], "b")
        self.assertEqual(result["state_index"], 5)
        prior = result["details"]["prior_ambiguous"]
        self.assertEqual(prior["reason_code"], "initial_proximity_only")
        self.assertEqual(prior["state_index"], 1)
        self.assertEqual(prior["confirmed_state_index"], 3)

    def test_sustained_simultaneous_then_later_selection(self):
        result = detect_selection(
            series(
                [0.0, 1.1, 1.1, 1.1, 0.8, 0.82, 0.85],
                {"a": 1.0, "b": 1.2},
            ),
            params(),
        )
        self.assertEqual(result["status"], "selected")
        self.assertEqual(result["selected_id"], "a")
        self.assertEqual(result["state_index"], 4)
        self.assertEqual(
            result["details"]["prior_ambiguous"]["reason_code"],
            "simultaneous_approach",
        )

    def test_run_incomplete_at_window_end_is_ambiguous(self):
        result = detect_selection(
            series([0.0, 0.5, 0.75, 0.8], AB), params()
        )
        self.assertEqual(result["status"], "ambiguous")
        self.assertEqual(
            result["reason_code"], "sustain_incomplete_at_window_end"
        )
        self.assertEqual(result["state_index"], 2)
        self.assertIsNone(result["confirmed_state_index"])

    def test_state_index_gap_is_unevaluable(self):
        gapped = series([0.0, 0.5, 0.75, 0.8, 0.85], AB)
        del gapped[2]
        result = detect_selection(gapped, params())
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(result["reason_code"], "state_index_gap")

    def test_window_start_missing_is_unevaluable(self):
        result = detect_selection(
            series([0.0, 0.5, 0.75], AB),
            params(observation_start_state_index=1),
        )
        # Window starts at index 1 which exists; baseline is index 1.
        self.assertNotEqual(
            result["reason_code"], "observation_window_start_missing"
        )
        result = detect_selection(
            series([0.0, 0.5, 0.75], AB),
            params(observation_start_state_index=5),
        )
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(
            result["reason_code"], "observation_window_empty"
        )

    def test_window_end_beyond_series_is_unevaluable(self):
        result = detect_selection(
            series([0.0, 0.1, 0.2], AB),
            params(observation_end_state_index=10),
        )
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(
            result["reason_code"], "observation_window_incomplete"
        )

    def test_all_parameters_required_and_validated(self):
        with self.assertRaises(TypeError):
            SelectionParams(candidate_ids=("a", "b"))  # type: ignore
        with self.assertRaises(ValueError):
            params(approach_distance_m=0.0)
        with self.assertRaises(ValueError):
            params(separation_margin_m=-0.1)
        with self.assertRaises(ValueError):
            params(sustain_steps=0)
        with self.assertRaises(ValueError):
            params(observation_end_state_index=-1)

    def test_params_hash_identifies_registered_set(self):
        self.assertEqual(params().sha256(), params().sha256())
        self.assertNotEqual(
            params().sha256(),
            params(approach_distance_m=0.31).sha256(),
        )
        self.assertNotEqual(
            params().sha256(),
            params(candidate_ids=("b", "a")).sha256(),
        )

    def test_candidate_distance_series_alignment(self):
        data = candidate_distance_series(
            series([0.0, 0.5], AB), ("a", "b")
        )
        self.assertEqual(data["state_indices"], [0, 1])
        self.assertAlmostEqual(data["distances_m"]["a"][0], 1.0)
        self.assertAlmostEqual(data["distances_m"]["b"][1], 1.5)


if __name__ == "__main__":
    unittest.main()
