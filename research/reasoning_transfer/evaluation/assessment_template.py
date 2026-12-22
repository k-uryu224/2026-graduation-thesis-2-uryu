"""Generate blank human-assessment templates from episode records (step 34-9).

One blank assessment record is generated per information proposition in
the validated episode bundles. Every assessment item defined by the
existing assessment schema starts as ``not_assessed`` with empty evidence
and no rationale, regardless of whether the episode succeeded, failed or
ended without a success judgment. Nothing is classified or scored here:
proposition labels (A-D, OUT, HOLD) stay in the episode record and are
neither re-judged nor copied into the template, and no new assessment
criterion is invented -- the caller supplies ``criterion_id``.

The output is a JSON list of assessment records that pass the existing
``validate("assessment", ...)`` validator as-is, so a human evaluator can
fill in statuses, evidence, rationale and comparison run IDs and then
feed the result to the step 34-6 aggregation CLI. The output file is
created exclusively and is never overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

from research.reasoning_transfer.validation import (
    ValidationError,
    validate,
    validate_episode,
)

ASSESSMENT_ITEMS = (
    "input_retention",
    "behavior_response",
    "semantic_alignment",
    "execution_achievement",
    "mechanism",
    "basic_operation",
)
BUNDLE_KEYS = {"trial", "calls", "steps", "outcome"}


class TemplateError(ValueError):
    """Invalid template input or output conflict."""


def _validate_bundles(episodes):
    """Validate bundles; return their trials in input order."""
    if type(episodes) is not list:
        raise TemplateError("episodes must be a list of episode bundles")
    trials = []
    seen_runs = set()
    for bundle in episodes:
        if type(bundle) is not dict or set(bundle) != BUNDLE_KEYS:
            raise TemplateError(
                "episode bundle must have exactly the keys "
                "trial/calls/steps/outcome"
            )
        if type(bundle["calls"]) is not list or type(bundle["steps"]) is not list:
            raise TemplateError("bundle calls/steps must be lists")
        try:
            validate_episode(
                bundle["trial"], bundle["calls"], bundle["steps"], bundle["outcome"]
            )
        except ValidationError as exc:
            raise TemplateError(f"invalid episode bundle: {exc}") from exc
        run_id = bundle["trial"]["run_id"]
        if run_id in seen_runs:
            raise TemplateError(f"duplicate episode run_id: {run_id}")
        seen_runs.add(run_id)
        trials.append(bundle["trial"])
    return trials


def _blank_assessment(run_id, criterion_id, info_id):
    record = {
        "run_id": run_id,
        "criterion_id": criterion_id,
        "info_ids": [info_id],
        "comparison_run_ids": [],
    }
    for item in ASSESSMENT_ITEMS:
        record[item] = {
            "status": "not_assessed",
            "evidence": [],
            "rationale": None,
        }
    return record


def generate_assessment_templates(episodes, criterion_id):
    """Return one blank assessment per information proposition.

    episodes: list of bundles {"trial", "calls", "steps", "outcome"}.
    criterion_id: identifier supplied by the caller; it is recorded
    verbatim and never invented or interpreted here.

    Every generated record references an existing (run_id, info_id) pair
    from a validated episode and passes validate("assessment", ...).
    Episodes without information propositions contribute no templates.
    Input records are not modified. Raises TemplateError on any invalid
    input; no partial template list is returned.
    """
    trials = _validate_bundles(episodes)
    # Validate the caller-supplied criterion_id against the assessment
    # schema even when no proposition ends up generating a template.
    try:
        validate("assessment", _blank_assessment("run", criterion_id, "info"))
    except ValidationError as exc:
        raise TemplateError(f"invalid criterion_id: {exc}") from exc
    templates = []
    for trial in trials:
        for info in trial["information"]:
            record = _blank_assessment(
                trial["run_id"], criterion_id, info["info_id"]
            )
            try:
                validate("assessment", record)
            except ValidationError as exc:
                raise TemplateError(
                    f"generated template is invalid: {exc}"
                ) from exc
            templates.append(record)
    return templates


def _load_episodes(paths):
    """Load JSON files; each file holds one bundle object or a list."""
    episodes = []
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TemplateError(f"cannot read {path}: {exc}") from exc
        if type(data) is list:
            episodes.extend(data)
        elif type(data) is dict:
            episodes.append(data)
        else:
            raise TemplateError(f"{path}: expected a JSON object or list")
    return episodes


def write_templates(output_path, templates):
    """Write the template JSON list exclusively; never overwrite."""
    path = Path(output_path)
    if not path.parent.is_dir():
        raise TemplateError(f"output directory does not exist: {path.parent}")
    payload = json.dumps(templates, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise TemplateError(f"output already exists, not overwriting: {path}") from exc
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate blank human-assessment templates from "
        "validated episode records (no classification or scoring; "
        "no VLA, LIBERO or GPU)"
    )
    parser.add_argument("--episodes", nargs="+", required=True,
                        help="episode bundle JSON files (object or list per file)")
    parser.add_argument("--criterion-id", required=True,
                        help="criterion identifier recorded verbatim in "
                        "each template (supplied by the evaluator)")
    parser.add_argument("--output", required=True,
                        help="new output JSON file (must not already exist)")
    args = parser.parse_args(argv)
    try:
        if Path(args.output).exists():
            raise TemplateError(
                f"output already exists, not overwriting: {args.output}"
            )
        episodes = _load_episodes(args.episodes)
        templates = generate_assessment_templates(episodes, args.criterion_id)
        write_templates(args.output, templates)
    except TemplateError as exc:
        print(f"assessment_template: {exc}", file=sys.stderr)
        return 2
    propositions = sum(len(bundle["trial"]["information"]) for bundle in episodes)
    print(
        "STEP34_9_TEMPLATE_OK "
        f"episodes={len(episodes)} "
        f"propositions={propositions} "
        f"templates={len(templates)} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
