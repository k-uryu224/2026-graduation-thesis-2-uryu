"""Mock tests for category D plan-event matching (no model / LIBERO)."""

import unittest

from research.reasoning_transfer.evaluation.plan_event import (
    AllowedPlan,
    PlanParams,
    RegionCondition,
    check_plan,
    extract_plan_events,
)


def snapshot(eef=(0.0, 0.0, 1.0), bowl=(0.5, 0.0, 0.9),
             cabinet_joint=(0.0,), cabinet_open=False,
             contact=False, placed=False):
    return {
        "schema_version": "env_snapshot/1",
        "phase": "step",
        "capture_status": "ok",
        "excluded_settling_steps": 0,
        "objects_of_interest": ["bowl_1", "plate_1"],
        "entities": [
            {
                "id": "bowl_1", "kind": "object", "position": list(bowl),
                "orientation": None, "orientation_kind": None,
                "joint_state": None, "is_open": None, "is_close": None,
                "status": "ok", "errors": [],
            },
            {
                "id": "plate_1", "kind": "object",
                "position": [0.5, 0.3, 0.9],
                "orientation": None, "orientation_kind": None,
                "joint_state": None, "is_open": None, "is_close": None,
                "status": "ok", "errors": [],
            },
            {
                "id": "cabinet_1", "kind": "fixture",
                "position": [0.8, 0.0, 0.9],
                "orientation": None, "orientation_kind": None,
                "joint_state": list(cabinet_joint),
                "is_open": cabinet_open, "is_close": not cabinet_open,
                "status": "ok", "errors": [],
            },
        ],
        "eef": {"position": list(eef), "source": "mock",
                "status": "ok", "errors": []},
        "gripper": {"qpos": [0.04, 0.04], "source": "mock",
                    "status": "ok", "errors": []},
        "contacts": [
            {"a": "gripper", "b": "bowl_1", "kind": "gripper_object",
             "contact": contact, "status": "ok", "error": None},
        ],
        "relations": [
            {"a": "bowl_1", "b": "plate_1", "contain": placed,
             "ontop": placed, "status": "ok", "error": None},
        ],
    }


def series(snapshots):
    return [
        {"state_index": index, "snapshot": snap}
        for index, snap in enumerate(snapshots)
    ]


def params(end=None):
    return PlanParams(
        observation_start_state_index=0,
        observation_end_state_index=end,
        approach_distance_m=0.15,
        lift_height_m=0.05,
        joint_change_threshold=0.1,
    )


def plan(plan_id, sequence, forbidden=()):
    return AllowedPlan(
        plan_id=plan_id,
        event_sequence=tuple(sequence),
        forbidden_events=tuple(forbidden),
    )


class ExtractPlanEventsTests(unittest.TestCase):
    def test_event_sequence_and_order(self):
        snapshots = [
            snapshot(),
            snapshot(eef=(0.42, 0.0, 0.95)),
            snapshot(eef=(0.45, 0.0, 0.92), contact=True),
            snapshot(eef=(0.45, 0.0, 1.0), bowl=(0.5, 0.0, 1.0),
                     contact=True),
            snapshot(eef=(0.5, 0.3, 1.0), bowl=(0.5, 0.3, 0.95),
                     contact=False, placed=True),
        ]
        result = extract_plan_events(series(snapshots), params())
        self.assertEqual(result["status"], "ok")
        keys = [event["event"] for event in result["events"]]
        self.assertEqual(
            keys,
            [
                "approach:bowl_1",
                "contact:bowl_1",
                "lift:bowl_1",
                "approach:plate_1",
                "placement:bowl_1:plate_1",
                "release:bowl_1",
            ],
        )
        indices = [event["state_index"] for event in result["events"]]
        self.assertEqual(indices, [1, 2, 3, 4, 4, 4])

    def test_initial_proximity_is_not_approach(self):
        snapshots = [
            snapshot(eef=(0.45, 0.0, 0.92)),
            snapshot(eef=(0.45, 0.0, 0.92)),
        ]
        result = extract_plan_events(series(snapshots), params())
        keys = [event["event"] for event in result["events"]]
        self.assertNotIn("approach:bowl_1", keys)

    def test_joint_open_and_move(self):
        snapshots = [
            snapshot(),
            snapshot(cabinet_joint=(-0.2,), cabinet_open=True),
        ]
        result = extract_plan_events(series(snapshots), params())
        keys = [event["event"] for event in result["events"]]
        self.assertIn("joint_open:cabinet_1", keys)
        self.assertIn("joint_move:cabinet_1", keys)

    def test_missing_position_is_unevaluable_input(self):
        bad = snapshot()
        bad["entities"][0]["position"] = None
        result = extract_plan_events(series([snapshot(), bad]), params())
        self.assertEqual(result["status"], "ok")
        reasons = {
            item["reason"] for item in result["unevaluable_inputs"]
        }
        self.assertIn("position_missing", reasons)

    def test_window_gap_is_unevaluable(self):
        entries = series([snapshot(), snapshot()])
        entries[1]["state_index"] = 3
        result = extract_plan_events(entries, params())
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(result["reason_code"], "state_index_gap")

    def test_params_all_required(self):
        with self.assertRaises(TypeError):
            PlanParams(observation_start_state_index=0)
        with self.assertRaises(ValueError):
            PlanParams(
                observation_start_state_index=0,
                observation_end_state_index=None,
                approach_distance_m=0.0,
                lift_height_m=0.05,
                joint_change_threshold=0.1,
            )


class CheckPlanTests(unittest.TestCase):
    def _route_series(self, cabinet_first):
        if cabinet_first:
            snapshots = [
                snapshot(),
                snapshot(cabinet_joint=(-0.2,), cabinet_open=True),
                snapshot(eef=(0.42, 0.0, 0.95),
                         cabinet_joint=(-0.2,), cabinet_open=True),
                snapshot(eef=(0.45, 0.0, 0.92), contact=True,
                         cabinet_joint=(-0.2,), cabinet_open=True),
            ]
        else:
            snapshots = [
                snapshot(),
                snapshot(eef=(0.42, 0.0, 0.95)),
                snapshot(eef=(0.45, 0.0, 0.92), contact=True),
                snapshot(eef=(0.45, 0.0, 0.92), contact=True,
                         cabinet_joint=(-0.2,), cabinet_open=True),
            ]
        return series(snapshots)

    def test_multiple_valid_routes_accepted(self):
        plans = [
            plan("cabinet_first", [
                "joint_open:cabinet_1", "approach:bowl_1",
                "contact:bowl_1",
            ]),
            plan("bowl_first", [
                "approach:bowl_1", "contact:bowl_1",
                "joint_open:cabinet_1",
            ]),
        ]
        for cabinet_first, expected in (
            (True, "cabinet_first"), (False, "bowl_first")
        ):
            result = check_plan(
                self._route_series(cabinet_first), params(), plans,
                precedence_constraints=(), switch_conditions=(),
                region_conditions=(),
            )
            self.assertEqual(result["status"], "aligned")
            self.assertEqual(result["matched_plan_id"], expected)

    def test_order_violation_reported_separately(self):
        plans = [plan("any", ["approach:bowl_1", "contact:bowl_1"])]
        result = check_plan(
            self._route_series(cabinet_first=False), params(), plans,
            precedence_constraints=(
                ("joint_open:cabinet_1", "contact:bowl_1"),
            ),
            switch_conditions=(), region_conditions=(),
        )
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("order_violation", codes)

    def test_switch_condition_unmet_reported_separately(self):
        plans = [plan("any", ["approach:bowl_1", "contact:bowl_1"])]
        result = check_plan(
            self._route_series(cabinet_first=False), params(), plans,
            precedence_constraints=(),
            switch_conditions=(
                ("joint_open:cabinet_1", "contact:bowl_1"),
            ),
            region_conditions=(),
        )
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("switch_condition_unmet", codes)

    def test_same_step_switch_is_ambiguous(self):
        snapshots = [
            snapshot(),
            snapshot(eef=(0.42, 0.0, 0.95)),
            snapshot(eef=(0.45, 0.0, 0.92), contact=True,
                     cabinet_joint=(-0.2,), cabinet_open=True),
        ]
        plans = [plan("any", ["approach:bowl_1", "contact:bowl_1"])]
        result = check_plan(
            series(snapshots), params(), plans,
            precedence_constraints=(),
            switch_conditions=(
                ("joint_open:cabinet_1", "contact:bowl_1"),
            ),
            region_conditions=(),
        )
        self.assertEqual(result["status"], "ambiguous")
        codes = [
            item["reason_code"] for item in result["ambiguous_reasons"]
        ]
        self.assertIn("same_step_switch_unresolvable", codes)

    def test_region_unevaluable_reported_separately(self):
        plans = [plan("any", ["approach:bowl_1", "contact:bowl_1"])]
        region = RegionCondition(
            region_id="via_region", subject_id="eef", mode="enter",
            center=None, half_extents=None,
        )
        result = check_plan(
            self._route_series(cabinet_first=True), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(region,),
        )
        self.assertEqual(result["status"], "unevaluable")
        self.assertEqual(result["matched_plan_id"], "any")
        codes = [
            item["reason_code"] for item in result["unevaluable_reasons"]
        ]
        self.assertIn("region_unevaluable", codes)
        self.assertEqual(
            result["region_results"][0]["reason_code"],
            "region_geometry_not_registered",
        )

    def test_region_enter_and_avoid(self):
        plans = [plan("any", ["approach:bowl_1"])]
        enter = RegionCondition(
            region_id="near_bowl", subject_id="eef", mode="enter",
            center=(0.45, 0.0, 0.95), half_extents=(0.1, 0.1, 0.1),
        )
        avoid = RegionCondition(
            region_id="far_zone", subject_id="eef", mode="avoid",
            center=(-0.5, -0.5, 0.5), half_extents=(0.1, 0.1, 0.1),
        )
        result = check_plan(
            self._route_series(cabinet_first=True), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(enter, avoid),
        )
        self.assertEqual(result["status"], "aligned")
        statuses = {
            item["region_id"]: item["status"]
            for item in result["region_results"]
        }
        self.assertEqual(statuses["near_bowl"], "satisfied")
        self.assertEqual(statuses["far_zone"], "satisfied")

    def test_region_avoid_violation(self):
        plans = [plan("any", ["approach:bowl_1"])]
        avoid = RegionCondition(
            region_id="near_bowl", subject_id="eef", mode="avoid",
            center=(0.45, 0.0, 0.95), half_extents=(0.1, 0.1, 0.1),
        )
        result = check_plan(
            self._route_series(cabinet_first=True), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(avoid,),
        )
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("region_violation", codes)

    def test_no_plan_matched_and_forbidden(self):
        snapshots = [
            snapshot(),
            snapshot(eef=(0.42, 0.0, 0.95)),
            snapshot(eef=(0.45, 0.0, 0.92), contact=True),
        ]
        plans = [plan(
            "needs_lift",
            ["approach:bowl_1", "lift:bowl_1"],
            forbidden=("contact:bowl_1",),
        )]
        result = check_plan(
            series(snapshots), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(),
        )
        self.assertEqual(result["status"], "not_aligned")
        self.assertIsNone(result["matched_plan_id"])
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("no_allowed_plan_matched", codes)

    def test_forbidden_event_on_matched_plan(self):
        plans = [plan(
            "approach_only", ["approach:bowl_1"],
            forbidden=("contact:bowl_1",),
        )]
        result = check_plan(
            self._route_series(cabinet_first=True), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(),
        )
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("forbidden_event", codes)

    def test_no_allowed_plan_is_unevaluable(self):
        result = check_plan(
            self._route_series(cabinet_first=True), params(), [],
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(),
        )
        self.assertEqual(result["status"], "unevaluable")
        codes = [
            item["reason_code"] for item in result["unevaluable_reasons"]
        ]
        self.assertIn("no_allowed_plan_registered", codes)

    def test_registration_hash_identifies_parameters(self):
        plans = [plan("any", ["approach:bowl_1"])]
        first = check_plan(
            self._route_series(cabinet_first=True), params(), plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(),
        )
        other_params = PlanParams(
            observation_start_state_index=0,
            observation_end_state_index=None,
            approach_distance_m=0.2,
            lift_height_m=0.05,
            joint_change_threshold=0.1,
        )
        second = check_plan(
            self._route_series(cabinet_first=True), other_params, plans,
            precedence_constraints=(), switch_conditions=(),
            region_conditions=(),
        )
        self.assertNotEqual(
            first["registration_sha256"], second["registration_sha256"]
        )
        self.assertEqual(len(first["registration_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()


from research.reasoning_transfer.evaluation.plan_event import (
    AllowedPolicy,
    DPairRecord,
    PairDifference,
    PathCondition,
    aggregate_d_pairs,
    build_d_pair_record,
    check_pair_identifiability,
    check_policy,
)


def policy(policy_id, sequence, forbidden=(), precedence=(), switch=(),
           regions=(), paths=()):
    return AllowedPolicy(
        policy_id=policy_id,
        event_sequence=tuple(sequence),
        forbidden_events=tuple(forbidden),
        precedence_constraints=tuple(precedence),
        switch_conditions=tuple(switch),
        region_conditions=tuple(regions),
        path_conditions=tuple(paths),
    )


def region(region_id, center, half=(0.1, 0.1, 0.1), mode="enter"):
    return RegionCondition(
        region_id=region_id, subject_id="eef", mode=mode,
        center=center, half_extents=half,
    )


class CheckPolicyTests(unittest.TestCase):
    def _series(self):
        # EEF travels (0,0,1) -> (0.2,0,1) -> bowl -> contact.
        return series([
            snapshot(eef=(0.0, 0.0, 1.0)),
            snapshot(eef=(0.2, 0.0, 1.0)),
            snapshot(eef=(0.42, 0.0, 0.95)),
            snapshot(eef=(0.45, 0.0, 0.92), contact=True),
        ])

    def test_integrated_aligned_with_path(self):
        path = PathCondition(
            path_id="via_mid", subject_id="eef",
            regions=(
                region("mid", (0.2, 0.0, 1.0)),
                region("near_bowl", (0.45, 0.0, 0.95)),
            ),
        )
        result = check_policy(self._series(), params(), [
            policy("p", ["approach:bowl_1", "contact:bowl_1"],
                   paths=(path,)),
        ])
        self.assertEqual(result["status"], "aligned")
        self.assertEqual(result["matched_policy_id"], "p")
        path_result = result["policy_results"][0]["path_results"][0]
        self.assertEqual(path_result["status"], "satisfied")
        self.assertEqual(
            path_result["first_inside_state_indices"], [1, 2]
        )

    def test_multiple_allowed_policies_any_satisfied(self):
        # First policy demands cabinet first (violated); second is the
        # observed route.  Any satisfied policy decides aligned.
        result = check_policy(self._series(), params(), [
            policy("cabinet_first",
                   ["joint_open:cabinet_1", "contact:bowl_1"]),
            policy("direct", ["approach:bowl_1", "contact:bowl_1"]),
        ])
        self.assertEqual(result["status"], "aligned")
        self.assertEqual(result["matched_policy_id"], "direct")
        statuses = [item["status"] for item in result["policy_results"]]
        self.assertEqual(statuses, ["not_aligned", "aligned"])

    def test_path_order_violation_is_path_violation(self):
        path = PathCondition(
            path_id="reverse", subject_id="eef",
            regions=(
                region("near_bowl", (0.45, 0.0, 0.95)),
                region("mid", (0.2, 0.0, 1.0)),
            ),
        )
        result = check_policy(self._series(), params(), [
            policy("p", ["approach:bowl_1"], paths=(path,)),
        ])
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("path_violation", codes)
        details = [item.get("detail") for item in result["violations"]]
        self.assertIn("path_order_violation", details)

    def test_path_region_not_entered_is_path_violation(self):
        path = PathCondition(
            path_id="via_far", subject_id="eef",
            regions=(region("far", (-0.5, -0.5, 0.5)),),
        )
        result = check_policy(self._series(), params(), [
            policy("p", ["approach:bowl_1"], paths=(path,)),
        ])
        self.assertEqual(result["status"], "not_aligned")
        details = [item.get("detail") for item in result["violations"]]
        self.assertIn("path_region_not_entered", details)

    def test_same_step_path_order_is_ambiguous(self):
        # Both regions first entered at the same state_index.
        path = PathCondition(
            path_id="same_step", subject_id="eef",
            regions=(
                region("a", (0.42, 0.0, 0.95)),
                region("b", (0.45, 0.0, 0.92)),
            ),
        )
        result = check_policy(self._series(), params(), [
            policy("p", ["approach:bowl_1"], paths=(path,)),
        ])
        self.assertEqual(result["status"], "ambiguous")
        codes = [
            item["reason_code"] for item in result["ambiguous_reasons"]
        ]
        self.assertIn("same_step_path_order_unresolvable", codes)
        # Same-step ambiguity is a measurement limit, not behavioural
        # ambiguity: it must not enter the pair denominator as a
        # failure.
        self.assertEqual(result["ambiguity_kind"], "measurement")

    def test_missing_region_geometry_is_unevaluable(self):
        path = PathCondition(
            path_id="unknown_geometry", subject_id="eef",
            regions=(region("mid", None, half=None),),
        )
        result = check_policy(self._series(), params(), [
            policy("p", ["approach:bowl_1"], paths=(path,)),
        ])
        self.assertEqual(result["status"], "unevaluable")
        codes = [
            item["reason_code"] for item in result["unevaluable_reasons"]
        ]
        self.assertIn("region_unevaluable", codes)

    def test_order_switch_and_region_integrated(self):
        # Order violation, switch unmet, and region violation are
        # distinct reason codes inside one integrated result.
        result = check_policy(self._series(), params(), [
            policy(
                "p", ["approach:bowl_1", "contact:bowl_1"],
                precedence=(("joint_open:cabinet_1", "contact:bowl_1"),),
                switch=(("joint_open:cabinet_1", "contact:bowl_1"),),
                regions=(region("near_bowl", (0.45, 0.0, 0.95),
                                mode="avoid"),),
            ),
        ])
        self.assertEqual(result["status"], "not_aligned")
        codes = [item["reason_code"] for item in result["violations"]]
        self.assertIn("order_violation", codes)
        self.assertIn("switch_condition_unmet", codes)
        self.assertIn("region_violation", codes)

    def test_unevaluable_policy_keeps_result_unevaluable(self):
        # One policy definitely violated, another cannot be judged:
        # the whole result is unevaluable, not a failure.
        path = PathCondition(
            path_id="unknown_geometry", subject_id="eef",
            regions=(region("mid", None, half=None),),
        )
        result = check_policy(self._series(), params(), [
            policy("violated", ["joint_open:cabinet_1"]),
            policy("unknown", ["approach:bowl_1"], paths=(path,)),
        ])
        self.assertEqual(result["status"], "unevaluable")

    def test_no_policy_registered_is_unevaluable(self):
        result = check_policy(self._series(), params(), [])
        self.assertEqual(result["status"], "unevaluable")
        codes = [
            item["reason_code"] for item in result["unevaluable_reasons"]
        ]
        self.assertIn("no_allowed_policy_registered", codes)


def identifiable_policies():
    # Branch 0 opens the cabinet before contact; branch 1 contacts
    # the bowl before opening the cabinet.  The same observed event
    # sequence cannot satisfy both orders.
    return (
        (policy("cabinet_first",
                ["joint_open:cabinet_1", "contact:bowl_1"]),),
        (policy("bowl_first",
                ["contact:bowl_1", "joint_open:cabinet_1"]),),
    )


def identifiable_difference():
    return PairDifference(branch_signatures=(
        ("joint_open:cabinet_1", "contact:bowl_1"),
        ("contact:bowl_1", "joint_open:cabinet_1"),
    ))


def aligned_observed():
    return (
        (("joint_open:cabinet_1", 1), ("contact:bowl_1", 2)),
        (("contact:bowl_1", 1), ("joint_open:cabinet_1", 2)),
    )


class AggregateDPairsTests(unittest.TestCase):
    def _record(self, pair_id, statuses, evaluable=True, basic=True,
                presented=2, retained=2, validity=2,
                branch_allowed_policies=None, difference=None,
                branch_observed_events=None):
        return DPairRecord(
            pair_id=pair_id,
            presented_propositions=presented,
            retained_propositions=retained,
            validity_confirmed_propositions=validity,
            preregistered_evaluable=evaluable,
            basic_operation_confirmed=basic,
            branch_statuses=tuple(statuses),
            branch_allowed_policies=(
                identifiable_policies()
                if branch_allowed_policies is None
                else branch_allowed_policies
            ),
            difference=(
                identifiable_difference()
                if difference is None else difference
            ),
            branch_observed_events=(
                aligned_observed()
                if branch_observed_events is None
                else branch_observed_events
            ),
        )

    def test_pair_metric_denominators_separated(self):
        records = [
            self._record("aligned", ("aligned", "aligned")),
            self._record("one_wrong", ("aligned", "not_aligned")),
            self._record(
                "behavioral", ("aligned", "ambiguous_behavioral")
            ),
            self._record(
                "measurement", ("aligned", "ambiguous_measurement")
            ),
            self._record("unevaluable", ("aligned", "unevaluable")),
            self._record("missing", ("aligned", None)),
            self._record("excluded", ("aligned", "aligned"),
                         evaluable=False),
            self._record("basic", ("aligned", "aligned"), basic=False),
        ]
        result = aggregate_d_pairs(records)
        self.assertEqual(result["preregistered_pairs"], 8)
        self.assertEqual(result["pairs"], 8)
        self.assertEqual(result["presented_propositions"], 16)
        self.assertEqual(result["retained_propositions"], 16)
        self.assertEqual(result["validity_confirmed_propositions"], 16)
        self.assertEqual(result["preregistered_evaluable_pairs"], 7)
        self.assertEqual(result["basic_operation_not_confirmed_pairs"], 1)
        self.assertEqual(result["target_pairs"], 6)
        self.assertEqual(result["identifiable_pairs"], 6)
        self.assertEqual(result["non_identifiable_pairs"], 0)
        self.assertEqual(result["difference_observed_pairs"], 1)
        self.assertEqual(result["behavioral_nonresponse_pairs"], 0)
        self.assertEqual(result["excluded_pairs"], 2)
        # Behavioural ambiguity stays in the denominator as not
        # aligned; measurement ambiguity, unevaluable, and missing
        # input are excluded from it.
        self.assertEqual(result["denominator_pairs"], 3)
        self.assertEqual(result["numerator_pairs"], 1)
        self.assertAlmostEqual(result["d_pair_alignment_rate"], 1 / 3)
        self.assertEqual(result["behavioral_ambiguous_pairs"], 1)
        self.assertEqual(result["measurement_unevaluable_pairs"], 3)
        self.assertEqual(result["ambiguous_pairs"], 2)
        self.assertEqual(result["unevaluable_pairs"], 3)
        self.assertEqual(result["missing_input_pairs"], 1)
        self.assertEqual(result["coverage"], 0.5)
        self.assertEqual(
            result["measurement_reason_counts"],
            {
                "branch_ambiguous_measurement": 1,
                "branch_unevaluable": 1,
                "branch_input_missing": 1,
            },
        )
        outcomes = {
            item["pair_id"]: item["outcome"]
            for item in result["pair_results"]
        }
        self.assertEqual(outcomes["behavioral"], "not_aligned")
        self.assertEqual(
            outcomes["measurement"], "measurement_unevaluable"
        )
        self.assertEqual(outcomes["missing"], "measurement_unevaluable")
        self.assertEqual(outcomes["excluded"], "excluded")
        self.assertEqual(outcomes["basic"], "excluded")

    def test_behavioral_ambiguity_cannot_raise_rate(self):
        # Adding behaviourally ambiguous pairs must never raise the
        # rate: they remain in the denominator as not aligned.
        base = aggregate_d_pairs([
            self._record("aligned", ("aligned", "aligned")),
            self._record("wrong", ("aligned", "not_aligned")),
        ])
        self.assertEqual(base["d_pair_alignment_rate"], 0.5)
        with_behavioral = aggregate_d_pairs([
            self._record("aligned", ("aligned", "aligned")),
            self._record("wrong", ("aligned", "not_aligned")),
            self._record(
                "behavioral1", ("ambiguous_behavioral", "aligned")
            ),
            self._record(
                "behavioral2",
                ("ambiguous_behavioral", "ambiguous_behavioral"),
            ),
        ])
        self.assertEqual(with_behavioral["denominator_pairs"], 4)
        self.assertEqual(with_behavioral["numerator_pairs"], 1)
        self.assertEqual(with_behavioral["d_pair_alignment_rate"], 0.25)
        self.assertLess(
            with_behavioral["d_pair_alignment_rate"],
            base["d_pair_alignment_rate"],
        )
        # Even against an otherwise perfect record, behavioural
        # ambiguity lowers the rate instead of being excluded.
        perfect = aggregate_d_pairs([
            self._record("aligned", ("aligned", "aligned")),
            self._record(
                "behavioral", ("aligned", "ambiguous_behavioral")
            ),
        ])
        self.assertEqual(perfect["d_pair_alignment_rate"], 0.5)

    def test_measurement_ambiguity_is_not_a_failure(self):
        # Same-step order unknown is a measurement limit: excluded
        # from the denominator, counted by reason, coverage reported.
        result = aggregate_d_pairs([
            self._record("aligned", ("aligned", "aligned")),
            self._record(
                "same_step", ("aligned", "ambiguous_measurement")
            ),
        ])
        self.assertEqual(result["denominator_pairs"], 1)
        self.assertEqual(result["numerator_pairs"], 1)
        self.assertEqual(result["d_pair_alignment_rate"], 1.0)
        self.assertEqual(result["not_aligned_pairs"], 0)
        self.assertEqual(result["measurement_unevaluable_pairs"], 1)
        self.assertEqual(result["coverage"], 0.5)
        outcomes = {
            item["pair_id"]: (item["outcome"], item["reason_code"])
            for item in result["pair_results"]
        }
        self.assertEqual(
            outcomes["same_step"],
            ("measurement_unevaluable", "branch_ambiguous_measurement"),
        )

    def test_definite_mismatch_decides_despite_measurement_gap(self):
        # A definite mismatch (or behavioural ambiguity) on one branch
        # keeps the pair in the denominator even if the other branch
        # is measurement-unevaluable; the measurement reason is kept.
        result = aggregate_d_pairs([
            self._record("wrong", ("not_aligned", "unevaluable")),
            self._record(
                "behavioral",
                ("ambiguous_behavioral", "ambiguous_measurement"),
            ),
        ])
        self.assertEqual(result["denominator_pairs"], 2)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertEqual(result["d_pair_alignment_rate"], 0.0)
        self.assertEqual(result["measurement_unevaluable_pairs"], 0)
        reasons = {
            item["pair_id"]: item["measurement_reasons"]
            for item in result["pair_results"]
        }
        self.assertEqual(reasons["wrong"], ["branch_unevaluable"])
        self.assertEqual(
            reasons["behavioral"], ["branch_ambiguous_measurement"]
        )

    def test_no_judgeable_pairs_rate_is_none(self):
        result = aggregate_d_pairs([
            self._record("missing", (None, None)),
        ])
        self.assertEqual(result["denominator_pairs"], 0)
        self.assertIsNone(result["d_pair_alignment_rate"])
        self.assertEqual(result["missing_input_pairs"], 1)
        self.assertEqual(result["coverage"], 0.0)

    def test_pair_record_validation(self):
        with self.assertRaises(ValueError):
            self._record("bad", ("aligned",))
        with self.assertRaises(ValueError):
            self._record("bad", ("aligned", "unknown_status"))
        # Unsplit ambiguous must be classified before registration.
        with self.assertRaises(ValueError):
            self._record("bad", ("aligned", "ambiguous"))
        with self.assertRaises(ValueError):
            self._record("bad", ("aligned", "aligned"), retained=3)
        with self.assertRaises(ValueError):
            aggregate_d_pairs([
                self._record("dup", ("aligned", "aligned")),
                self._record("dup", ("aligned", "aligned")),
            ])


class PairIdentifiabilityTests(unittest.TestCase):
    def _record(self, pair_id, statuses, **kwargs):
        return AggregateDPairsTests()._record(pair_id, statuses, **kwargs)

    def test_order_difference_is_identifiable(self):
        result = check_pair_identifiability(
            identifiable_policies(), identifiable_difference()
        )
        self.assertTrue(result["identifiable"])
        self.assertEqual(result["reason_code"], "pair_identifiable")
        self.assertEqual(result["reasons"], [])
        self.assertEqual(len(result["registration_sha256"]), 64)

    def test_precedence_guaranteed_signature_is_identifiable(self):
        # The signature order is guaranteed by a precedence
        # constraint, not only by the event sequence itself.
        policies = (
            (policy("cabinet_first", ["contact:bowl_1"],
                    precedence=(("joint_open:cabinet_1",
                                 "contact:bowl_1"),)),),
            (policy("bowl_first",
                    ["contact:bowl_1", "joint_open:cabinet_1"]),),
        )
        result = check_pair_identifiability(
            policies, identifiable_difference()
        )
        self.assertTrue(result["identifiable"])

    def test_forbidden_events_can_separate_branches(self):
        policies = (
            (policy("contact_only", ["contact:bowl_1"],
                    forbidden=("joint_open:cabinet_1",)),),
            (policy("cabinet_only", ["joint_open:cabinet_1"],
                    forbidden=("contact:bowl_1",)),),
        )
        difference = PairDifference(branch_signatures=(
            ("contact:bowl_1",),
            ("joint_open:cabinet_1",),
        ))
        result = check_pair_identifiability(policies, difference)
        self.assertTrue(result["identifiable"])

    def test_overlapping_policies_excluded_before_execution(self):
        # Both branches allow the same behaviour, so aligned results
        # on both branches would not identify information use.
        same = (policy("same", ["approach:bowl_1", "contact:bowl_1"]),)
        policies = (same, same)
        difference = PairDifference(branch_signatures=(
            ("approach:bowl_1", "contact:bowl_1"),
            ("contact:bowl_1",),
        ))
        check = check_pair_identifiability(policies, difference)
        self.assertFalse(check["identifiable"])
        codes = [item["reason_code"] for item in check["reasons"]]
        self.assertIn("allowed_policies_overlap", codes)
        result = aggregate_d_pairs([
            self._record(
                "overlap", ("aligned", "aligned"),
                branch_allowed_policies=policies,
                difference=difference,
            ),
        ])
        self.assertEqual(result["non_identifiable_pairs"], 1)
        self.assertEqual(result["target_pairs"], 0)
        self.assertEqual(result["denominator_pairs"], 0)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertIsNone(result["d_pair_alignment_rate"])
        self.assertIsNone(result["coverage"])
        pair = result["pair_results"][0]
        self.assertEqual(pair["outcome"], "excluded")
        self.assertEqual(pair["reason_code"], "pair_not_identifiable")
        self.assertFalse(pair["identifiable"])

    def test_alternative_route_overlap_is_not_identifiable(self):
        # Branch 0 also allows the branch-1 route, so its signature
        # is not guaranteed and the policies overlap.
        policies = (
            (
                policy("cabinet_first",
                       ["joint_open:cabinet_1", "contact:bowl_1"]),
                policy("bowl_first",
                       ["contact:bowl_1", "joint_open:cabinet_1"]),
            ),
            (policy("bowl_first",
                    ["contact:bowl_1", "joint_open:cabinet_1"]),),
        )
        check = check_pair_identifiability(
            policies, identifiable_difference()
        )
        self.assertFalse(check["identifiable"])
        codes = [item["reason_code"] for item in check["reasons"]]
        self.assertIn("difference_signature_not_guaranteed", codes)
        self.assertIn("allowed_policies_overlap", codes)

    def test_identical_event_sequences_are_nonresponse(self):
        # Both branches aligned by status, but the observed action
        # sequence did not change with the information.
        identical = (
            (("joint_open:cabinet_1", 1), ("contact:bowl_1", 2)),
            (("joint_open:cabinet_1", 1), ("contact:bowl_1", 2)),
        )
        result = aggregate_d_pairs([
            self._record("same", ("aligned", "aligned"),
                         branch_observed_events=identical),
        ])
        self.assertEqual(result["denominator_pairs"], 1)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertEqual(result["d_pair_alignment_rate"], 0.0)
        self.assertEqual(result["behavioral_nonresponse_pairs"], 1)
        pair = result["pair_results"][0]
        self.assertEqual(pair["outcome"], "not_aligned")
        self.assertEqual(
            pair["reason_code"], "identical_branch_event_sequences"
        )
        self.assertEqual(pair["difference_outcome"], "identical")

    def test_missing_difference_is_nonresponse(self):
        observed = (
            (("joint_open:cabinet_1", 1), ("contact:bowl_1", 2)),
            (("contact:bowl_1", 1),),
        )
        result = aggregate_d_pairs([
            self._record("no_difference", ("aligned", "aligned"),
                         branch_observed_events=observed),
        ])
        self.assertEqual(result["denominator_pairs"], 1)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertEqual(result["behavioral_nonresponse_pairs"], 1)
        pair = result["pair_results"][0]
        self.assertEqual(pair["reason_code"], "difference_not_observed")
        self.assertEqual(pair["difference_outcome"], "not_observed")

    def test_same_step_signature_order_is_measurement(self):
        # The signature events share one state_index, so their order
        # cannot be resolved from step-end snapshots: excluded from
        # the denominator, never a failure.
        observed = (
            (("joint_open:cabinet_1", 1), ("contact:bowl_1", 1)),
            (("contact:bowl_1", 1), ("joint_open:cabinet_1", 2)),
        )
        result = aggregate_d_pairs([
            self._record("same_step", ("aligned", "aligned"),
                         branch_observed_events=observed),
        ])
        self.assertEqual(result["denominator_pairs"], 0)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertEqual(result["not_aligned_pairs"], 0)
        self.assertEqual(result["measurement_unevaluable_pairs"], 1)
        self.assertEqual(result["coverage"], 0.0)
        pair = result["pair_results"][0]
        self.assertEqual(pair["outcome"], "measurement_unevaluable")
        self.assertEqual(
            pair["reason_code"], "difference_measurement_unresolvable"
        )
        self.assertEqual(
            result["measurement_reason_counts"],
            {"difference_measurement_unresolvable": 1},
        )

    def test_build_record_from_check_policy_results(self):
        cabinet_first = series([
            snapshot(),
            snapshot(cabinet_joint=(-0.2,), cabinet_open=True),
            snapshot(contact=True, cabinet_joint=(-0.2,),
                     cabinet_open=True),
        ])
        bowl_first = series([
            snapshot(),
            snapshot(contact=True),
            snapshot(contact=True, cabinet_joint=(-0.2,),
                     cabinet_open=True),
        ])
        policies = identifiable_policies()
        branch_results = (
            check_policy(cabinet_first, params(), policies[0]),
            check_policy(bowl_first, params(), policies[1]),
        )
        self.assertEqual(
            [item["status"] for item in branch_results],
            ["aligned", "aligned"],
        )
        record = build_d_pair_record(
            pair_id="built",
            presented_propositions=2,
            retained_propositions=2,
            validity_confirmed_propositions=2,
            preregistered_evaluable=True,
            basic_operation_confirmed=True,
            branch_allowed_policies=policies,
            difference=identifiable_difference(),
            branch_results=branch_results,
        )
        self.assertEqual(record.branch_statuses, ("aligned", "aligned"))
        result = aggregate_d_pairs([record])
        self.assertEqual(result["denominator_pairs"], 1)
        self.assertEqual(result["numerator_pairs"], 1)
        self.assertEqual(result["d_pair_alignment_rate"], 1.0)
        self.assertEqual(result["difference_observed_pairs"], 1)

    def test_build_record_same_behaviour_is_not_aligned(self):
        # The same behaviour in both branches cannot satisfy the
        # branch-1 order, so the pair stays in the denominator
        # without entering the numerator.
        cabinet_first = series([
            snapshot(),
            snapshot(cabinet_joint=(-0.2,), cabinet_open=True),
            snapshot(contact=True, cabinet_joint=(-0.2,),
                     cabinet_open=True),
        ])
        policies = identifiable_policies()
        record = build_d_pair_record(
            pair_id="same_behaviour",
            presented_propositions=2,
            retained_propositions=2,
            validity_confirmed_propositions=2,
            preregistered_evaluable=True,
            basic_operation_confirmed=True,
            branch_allowed_policies=policies,
            difference=identifiable_difference(),
            branch_results=(
                check_policy(cabinet_first, params(), policies[0]),
                check_policy(cabinet_first, params(), policies[1]),
            ),
        )
        self.assertEqual(
            record.branch_statuses, ("aligned", "not_aligned")
        )
        result = aggregate_d_pairs([record])
        self.assertEqual(result["denominator_pairs"], 1)
        self.assertEqual(result["numerator_pairs"], 0)
        self.assertEqual(result["d_pair_alignment_rate"], 0.0)

    def test_build_record_ambiguous_maps_to_measurement(self):
        ambiguous = {
            "status": "ambiguous",
            "ambiguity_kind": "measurement",
            "events": [
                {"event": "joint_open:cabinet_1", "state_index": 1},
                {"event": "contact:bowl_1", "state_index": 1},
            ],
        }
        aligned = {
            "status": "aligned",
            "ambiguity_kind": None,
            "events": [
                {"event": "contact:bowl_1", "state_index": 1},
                {"event": "joint_open:cabinet_1", "state_index": 2},
            ],
        }
        record = build_d_pair_record(
            pair_id="ambiguous",
            presented_propositions=2,
            retained_propositions=2,
            validity_confirmed_propositions=2,
            preregistered_evaluable=True,
            basic_operation_confirmed=True,
            branch_allowed_policies=identifiable_policies(),
            difference=identifiable_difference(),
            branch_results=(ambiguous, aligned),
        )
        self.assertEqual(
            record.branch_statuses,
            ("ambiguous_measurement", "aligned"),
        )
        result = aggregate_d_pairs([record])
        self.assertEqual(result["denominator_pairs"], 0)
        self.assertEqual(result["measurement_unevaluable_pairs"], 1)
        # Behavioural ambiguity cannot be asserted through a branch
        # result; it is derived from the difference outcome.
        with self.assertRaises(ValueError):
            build_d_pair_record(
                pair_id="bad",
                presented_propositions=2,
                retained_propositions=2,
                validity_confirmed_propositions=2,
                preregistered_evaluable=True,
                basic_operation_confirmed=True,
                branch_allowed_policies=identifiable_policies(),
                difference=identifiable_difference(),
                branch_results=(
                    {"status": "ambiguous", "ambiguity_kind": None,
                     "events": []},
                    aligned,
                ),
            )

    def test_difference_and_record_validation(self):
        with self.assertRaises(ValueError):
            PairDifference(branch_signatures=(
                ("contact:bowl_1",), ("contact:bowl_1",),
            ))
        with self.assertRaises(ValueError):
            PairDifference(branch_signatures=((), ("contact:bowl_1",)))
        with self.assertRaises(ValueError):
            PairDifference(branch_signatures=(
                ("contact:bowl_1", "contact:bowl_1"),
                ("joint_open:cabinet_1",),
            ))
        with self.assertRaises(ValueError):
            self._record(
                "bad", ("aligned", "aligned"),
                branch_allowed_policies=((), identifiable_policies()[1]),
            )
        with self.assertRaises(ValueError):
            self._record(
                "bad", ("aligned", "aligned"),
                branch_observed_events=(
                    (("contact:bowl_1", 1), ("contact:bowl_1", 2)),
                    aligned_observed()[1],
                ),
            )
        with self.assertRaises(ValueError):
            self._record(
                "bad", ("aligned", "aligned"),
                branch_observed_events=(
                    (("contact:bowl_1", 2), ("joint_open:cabinet_1", 1)),
                    aligned_observed()[1],
                ),
            )
