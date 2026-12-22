"""Fictional records only: blank assessment templates, no VLA/LIBERO/GPU."""
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from research.reasoning_transfer.evaluation.aggregate_records import (
    aggregate_records,
)
from research.reasoning_transfer.evaluation.assessment_template import (
    ASSESSMENT_ITEMS,
    TemplateError,
    generate_assessment_templates,
    main,
    write_templates,
)
from research.reasoning_transfer.validation import validate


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


class AssessmentTemplateTests(unittest.TestCase):
    def test_one_blank_template_per_proposition(self):
        episodes = [
            bundle("run-1", "smolvla", (("A",), ("A", "B"), ("OUT",))),
            bundle("run-2", "pi05", (("D",), ("HOLD",)), success=False),
            bundle("run-3", "xvla", (("C",),), success=None),
        ]
        before = copy.deepcopy(episodes)
        templates = generate_assessment_templates(episodes, "fixture-criterion")
        # Input records, including proposition labels, are not modified.
        self.assertEqual(episodes, before)
        self.assertEqual(
            [(t["run_id"], t["info_ids"]) for t in templates],
            [("run-1", ["i1"]), ("run-1", ["i2"]), ("run-1", ["i3"]),
             ("run-2", ["i1"]), ("run-2", ["i2"]), ("run-3", ["i1"])],
        )
        for record in templates:
            # Every template passes the existing assessment validator.
            validate("assessment", record)
            self.assertEqual(record["criterion_id"], "fixture-criterion")
            self.assertEqual(record["comparison_run_ids"], [])
            # No labels or claims are copied into the template.
            self.assertNotIn("labels", record)
            self.assertNotIn("claim", record)
            for item in ASSESSMENT_ITEMS:
                self.assertEqual(
                    record[item],
                    {"status": "not_assessed", "evidence": [], "rationale": None},
                )
        # Success, failure and no-judgment episodes all stay unassessed:
        # no status is inferred from the episode outcome.
        self.assertEqual(
            {t[item]["status"] for t in templates for item in ASSESSMENT_ITEMS},
            {"not_assessed"},
        )

    def test_templates_aggregate_as_unassessed_not_failures(self):
        episodes = [bundle("run-1", labels_list=(("A",), ("B",))),
                    bundle("run-2", "xvla", (("C",),), success=False)]
        templates = generate_assessment_templates(episodes, "fixture")
        result = aggregate_records(episodes, templates)
        self.assertEqual(result["denominators"]["assessments"], 3)
        for item in ASSESSMENT_ITEMS:
            counts = result["assessment_items"][item]
            self.assertEqual(counts["not_assessed"], 3)
            self.assertEqual(counts["fail"], 0)
            self.assertEqual(counts["denominator"], 3)

    def test_no_propositions_no_templates(self):
        episodes = [bundle("run-1", labels_list=())]
        self.assertEqual(generate_assessment_templates(episodes, "fixture"), [])
        self.assertEqual(generate_assessment_templates([], "fixture"), [])

    def test_invalid_inputs_stop_generation(self):
        good = bundle("run-1")
        bad_bundle = copy.deepcopy(good)
        bad_bundle["trial"]["supplied_instruction_sha256"] = "0" * 64
        cases = [
            ([bad_bundle], "fixture"),                 # invalid bundle
            ([good, copy.deepcopy(good)], "fixture"),  # duplicate run_id
            ([{"trial": good["trial"]}], "fixture"),   # missing bundle keys
            ("not-a-list", "fixture"),                 # episodes not a list
            ([good], "bad criterion!"),                # invalid criterion_id
            ([good], ""),                              # empty criterion_id
            ([bundle("run-1", labels_list=())], "bad criterion!"),
        ]
        for episodes, criterion_id in cases:
            with self.assertRaises(TemplateError):
                generate_assessment_templates(episodes, criterion_id)

    def test_output_overwrite_prevention_and_cli(self):
        episodes = [bundle("run-1", labels_list=(("A",), ("B",))),
                    bundle("run-2", "xvla", (("C",),), success=False)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "episodes.json").write_text(json.dumps(episodes))
            output = root / "templates.json"
            argv = ["--episodes", str(root / "episodes.json"),
                    "--criterion-id", "fixture-criterion",
                    "--output", str(output)]
            self.assertEqual(main(argv), 0)
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved), 3)
            for record in saved:
                validate("assessment", record)
            before = output.read_bytes()
            # Second run must refuse to overwrite and leave the file intact.
            self.assertEqual(main(argv), 2)
            self.assertEqual(output.read_bytes(), before)
            with self.assertRaises(TemplateError):
                write_templates(output, saved)
            self.assertEqual(output.read_bytes(), before)
            # Invalid input creates no output file.
            (root / "bad.json").write_text(json.dumps([{"trial": {}}]))
            bad_output = root / "bad-templates.json"
            self.assertEqual(
                main(["--episodes", str(root / "bad.json"),
                      "--criterion-id", "fixture",
                      "--output", str(bad_output)]), 2)
            self.assertFalse(bad_output.exists())
            # Missing output directory is an error, not created implicitly.
            missing = root / "no-such-dir" / "templates.json"
            self.assertEqual(
                main(["--episodes", str(root / "episodes.json"),
                      "--criterion-id", "fixture",
                      "--output", str(missing)]), 2)
            self.assertFalse(missing.parent.exists())


if __name__ == "__main__":
    unittest.main()
