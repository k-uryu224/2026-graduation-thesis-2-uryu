"""Fictional records only: aggregation counts, no VLA/LIBERO/GPU."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from research.reasoning_transfer.evaluation.aggregate_records import (
    AggregateError,
    aggregate_records,
    main,
    write_aggregate,
)

ITEMS = (
    "input_retention", "behavior_response", "semantic_alignment",
    "execution_achievement", "mechanism", "basic_operation",
)


def bundle(run_id="run-1", model="smolvla", labels_list=(("A",),), success=True):
    information = [
        dict(info_id=f"i{n + 1}", claim="fixture", labels=list(labels),
             origin="unknown", source_type="unknown", source_ref=None,
             form="language", truth="unknown", truth_evidence=None,
             confidence=None, reflection_targets=[])
        for n, labels in enumerate(labels_list)
    ]
    trial = dict(
        schema_version="1.0", classification_version="1.0", run_id=run_id,
        model=model, checkpoint="fixture", checkpoint_revision=None,
        adapter_revision=None, environment_revision=None, suite="fixture",
        task_id=0, condition_id="fixture", pair_id="fixture",
        policy_seed=42, environment_seed=42, max_steps=1,
        initial_state=dict(index=0, qpos=[0.0], qvel=[0.0]),
        control_mode="relative", original_instruction="fixture",
        supplied_instruction="fixture",
        supplied_instruction_sha256=hashlib.sha256(b"fixture").hexdigest(),
        information=information, environment_metadata=None,
    )
    if success is None:  # error run: no final success judgment
        outcome = dict(run_id=run_id, status="error", steps=0,
                       environment_success=None, stop_reason="error",
                       terminal_state_before_reset=None,
                       error_message="fixture error")
        return {"trial": trial, "calls": [], "steps": [], "outcome": outcome}
    call = dict(
        run_id=run_id, policy_call_id="call-1", step=1, rendered_text=None,
        input_ids=[1], attention_mask=[1], token_limit=48,
        truncation_side="left", original_instruction_retention="unknown",
        original_instruction_evidence=None,
        information_retention=[
            dict(info_id=info["info_id"], status="unknown", evidence=None)
            for info in information
        ],
        capture_status="actual", new_action_chunk=True,
    )
    def state(i):
        return dict(state_index=i, qpos=[float(i)], qvel=[0.0],
                    robot_state_ref=None, scene_state_ref=None, contact_ref=None)
    step = dict(
        run_id=run_id, step=1, policy_call_id="call-1", observation_refs=[],
        state_before=state(0), state_after=state(1), native_action=[0.0] * 7,
        environment_action_7d=[0.0] * 7, reward=0.0,
        terminated=success, truncated=False, environment_success=success,
    )
    outcome = dict(
        run_id=run_id, status="completed", steps=1,
        environment_success=success,
        stop_reason="terminated" if success else "max_steps",
        terminal_state_before_reset=True if success else None,
        error_message=None,
    )
    return {"trial": trial, "calls": [call], "steps": [step], "outcome": outcome}


def assessment(run_id="run-1", info_ids=("i1",), criterion="fixture", **statuses):
    record = dict(run_id=run_id, criterion_id=criterion,
                  info_ids=list(info_ids), comparison_run_ids=[])
    for item in ITEMS:
        status = statuses.get(item, "not_assessed")
        judged = status in ("pass", "fail")
        record[item] = dict(
            status=status,
            evidence=["fixture-evidence"] if judged else [],
            rationale="fixture" if judged else None,
        )
    if record["semantic_alignment"]["status"] == "pass":
        record["comparison_run_ids"] = ["run-other"]
    return record


class AggregateRecordsTests(unittest.TestCase):
    def test_single_and_multi_label_counts(self):
        episodes = [
            bundle("run-1", "smolvla", (("A",), ("A", "B"), ("OUT",))),
            bundle("run-2", "pi05", (("D",), ("HOLD",)), success=False),
        ]
        result = aggregate_records(episodes, [])
        self.assertEqual(result["denominators"],
                         {"episodes": 2, "propositions": 5, "assessments": 0})
        overall = result["overall"]
        self.assertEqual(overall["label_counts"],
                         {"A": 2, "B": 1, "C": 0, "D": 1, "OUT": 1, "HOLD": 1})
        # Multi-label proposition counted under each label.
        self.assertEqual(sum(overall["label_counts"].values()), 6)
        self.assertEqual(overall["multi_label_propositions"], 1)
        self.assertEqual(result["by_model"]["smolvla"]["propositions"], 3)
        self.assertEqual(result["by_model"]["smolvla"]["multi_label_propositions"], 1)
        self.assertEqual(result["by_model"]["pi05"]["label_counts"]["HOLD"], 1)
        self.assertEqual(result["by_model"]["xvla"]["episodes"], 0)

    def test_unassessed_and_no_judgment_are_not_failures(self):
        episodes = [bundle("run-1", success=None),
                    bundle("run-2", "xvla", success=False)]
        assessments = [assessment("run-1", mechanism="unknown")]
        result = aggregate_records(episodes, assessments)
        outcome = result["overall"]["task_outcome"]
        self.assertEqual(outcome, {"success": 0, "failure": 1,
                                   "no_judgment": 1, "denominator": 2})
        items = result["assessment_items"]
        self.assertEqual(items["mechanism"]["unknown"], 1)
        self.assertEqual(items["mechanism"]["fail"], 0)
        self.assertEqual(items["semantic_alignment"]["not_assessed"], 1)
        self.assertEqual(items["semantic_alignment"]["denominator"], 1)
        self.assertEqual(
            result["assessment_items_by_model"]["smolvla"]["mechanism"]["unknown"], 1)
        self.assertEqual(
            result["assessment_items_by_model"]["xvla"]["mechanism"]["denominator"], 0)

    def test_task_success_separate_from_semantic_alignment(self):
        episodes = [bundle("run-1", success=True),
                    bundle("run-2", "pi05", success=False)]
        assessments = [
            # Task succeeded but semantic alignment failed.
            assessment("run-1", input_retention="pass",
                       behavior_response="pass", semantic_alignment="fail"),
            # Task failed but semantic alignment passed.
            assessment("run-2", input_retention="pass",
                       behavior_response="pass", semantic_alignment="pass"),
        ]
        result = aggregate_records(episodes, assessments)
        self.assertEqual(result["overall"]["task_outcome"]["success"], 1)
        self.assertEqual(result["overall"]["task_outcome"]["failure"], 1)
        semantic = result["assessment_items"]["semantic_alignment"]
        self.assertEqual((semantic["pass"], semantic["fail"]), (1, 1))
        self.assertEqual(
            result["by_model"]["smolvla"]["task_outcome"]["success"], 1)
        self.assertEqual(
            result["assessment_items_by_model"]["smolvla"]
            ["semantic_alignment"]["fail"], 1)

    def test_invalid_inputs_stop_aggregation(self):
        good = bundle("run-1")
        bad_bundle = copy.deepcopy(good)
        bad_bundle["trial"]["supplied_instruction_sha256"] = "0" * 64
        cases = [
            ([bad_bundle], []),                                  # invalid bundle
            ([good, copy.deepcopy(good)], []),                   # duplicate run
            ([{"trial": good["trial"]}], []),                    # missing keys
            ([good], [assessment("run-missing")]),               # unknown run
            ([good], [assessment("run-1", info_ids=("i9",))]),   # unknown info
            ([good], [assessment("run-1"), assessment("run-1")]),  # duplicate
            # semantic pass without retention/response prerequisites
            ([good], [assessment("run-1", semantic_alignment="pass")]),
        ]
        for episodes, assessments in cases:
            with self.assertRaises(AggregateError):
                aggregate_records(episodes, assessments)

    def test_output_overwrite_prevention_and_cli(self):
        episodes = [bundle("run-1"), bundle("run-2", "xvla", success=False)]
        assessments = [assessment("run-1", basic_operation="pass")]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "episodes.json").write_text(json.dumps(episodes))
            (root / "assessment.json").write_text(json.dumps(assessments[0]))
            output = root / "aggregate.json"
            argv = ["--episodes", str(root / "episodes.json"),
                    "--assessments", str(root / "assessment.json"),
                    "--output", str(output)]
            self.assertEqual(main(argv), 0)
            saved = json.loads(output.read_text())
            self.assertEqual(saved["denominators"]["episodes"], 2)
            self.assertEqual(
                saved["assessment_items"]["basic_operation"]["pass"], 1)
            before = output.read_bytes()
            # Second run must refuse to overwrite and leave the file intact.
            self.assertEqual(main(argv), 2)
            self.assertEqual(output.read_bytes(), before)
            with self.assertRaises(AggregateError):
                write_aggregate(output, saved)
            self.assertEqual(output.read_bytes(), before)
            # Invalid input creates no output file.
            (root / "bad.json").write_text(json.dumps([{"trial": {}}]))
            bad_output = root / "bad-aggregate.json"
            self.assertEqual(
                main(["--episodes", str(root / "bad.json"),
                      "--output", str(bad_output)]), 2)
            self.assertFalse(bad_output.exists())


if __name__ == "__main__":
    unittest.main()
