"""Aggregate validated episode bundles and assessment records (step 34-6).

Counts only: no A-D re-judgment, no new scoring criteria, no rates.
Task success (outcome.environment_success) and semantic-alignment
assessment are reported separately. Unassessed/unknown judgments and
runs without a success judgment are never counted as failures.
Multi-label propositions are counted under each of their labels, so
label counts may sum to more than the proposition denominator; the
number of multi-label propositions is reported explicitly.

Input records are validated with the step 34-1 validators before any
counting; invalid input aborts aggregation. The output file is created
exclusively and is never overwritten.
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

AGGREGATE_VERSION = "1.0"
MODELS = ("smolvla", "pi05", "xvla")
LABELS = ("A", "B", "C", "D", "OUT", "HOLD")
ASSESSMENT_ITEMS = (
    "input_retention",
    "behavior_response",
    "semantic_alignment",
    "execution_achievement",
    "mechanism",
    "basic_operation",
)
ASSESSMENT_STATUSES = ("pass", "fail", "unknown", "not_assessed")
BUNDLE_KEYS = {"trial", "calls", "steps", "outcome"}


class AggregateError(ValueError):
    """Invalid aggregation input or output conflict."""


def _empty_group():
    return {
        "episodes": 0,
        "propositions": 0,
        "multi_label_propositions": 0,
        "label_counts": {label: 0 for label in LABELS},
        "task_outcome": {
            "success": 0,
            "failure": 0,
            "no_judgment": 0,
            "denominator": 0,
        },
    }


def _empty_items():
    return {
        item: {**{status: 0 for status in ASSESSMENT_STATUSES}, "denominator": 0}
        for item in ASSESSMENT_ITEMS
    }


def _validate_bundles(episodes):
    """Validate bundles; return {run_id: (trial, outcome)}."""
    if type(episodes) is not list:
        raise AggregateError("episodes must be a list of episode bundles")
    runs = {}
    for bundle in episodes:
        if type(bundle) is not dict or set(bundle) != BUNDLE_KEYS:
            raise AggregateError(
                "episode bundle must have exactly the keys "
                "trial/calls/steps/outcome"
            )
        if type(bundle["calls"]) is not list or type(bundle["steps"]) is not list:
            raise AggregateError("bundle calls/steps must be lists")
        try:
            validate_episode(
                bundle["trial"], bundle["calls"], bundle["steps"], bundle["outcome"]
            )
        except ValidationError as exc:
            raise AggregateError(f"invalid episode bundle: {exc}") from exc
        run_id = bundle["trial"]["run_id"]
        if run_id in runs:
            raise AggregateError(f"duplicate episode run_id: {run_id}")
        runs[run_id] = (bundle["trial"], bundle["outcome"])
    return runs


def _validate_assessments(assessments, runs):
    if type(assessments) is not list:
        raise AggregateError("assessments must be a list of assessment records")
    seen = set()
    for record in assessments:
        try:
            validate("assessment", record)
        except ValidationError as exc:
            raise AggregateError(f"invalid assessment record: {exc}") from exc
        run_id = record["run_id"]
        if run_id not in runs:
            raise AggregateError(
                f"assessment references unknown episode run_id: {run_id}"
            )
        known_info = {info["info_id"] for info in runs[run_id][0]["information"]}
        unknown_info = set(record["info_ids"]) - known_info
        if unknown_info:
            raise AggregateError(
                f"assessment references unknown info_ids for {run_id}: "
                f"{sorted(unknown_info)}"
            )
        identity = (run_id, record["criterion_id"], frozenset(record["info_ids"]))
        if identity in seen:
            raise AggregateError(f"duplicate assessment record: {identity[:2]}")
        seen.add(identity)


def aggregate_records(episodes, assessments):
    """Return raw counts with denominators for validated records.

    episodes: list of bundles {"trial", "calls", "steps", "outcome"}.
    assessments: list of assessment records (may be empty).
    Raises AggregateError on any invalid input; nothing is counted
    from a partially valid input set.
    """
    runs = _validate_bundles(episodes)
    _validate_assessments(assessments, runs)

    overall = _empty_group()
    by_model = {model: _empty_group() for model in MODELS}
    for trial, outcome in runs.values():
        for group in (overall, by_model[trial["model"]]):
            group["episodes"] += 1
            group["task_outcome"]["denominator"] += 1
            success = outcome["environment_success"]
            key = (
                "success" if success is True
                else "failure" if success is False
                else "no_judgment"
            )
            group["task_outcome"][key] += 1
            for info in trial["information"]:
                group["propositions"] += 1
                if len(info["labels"]) > 1:
                    group["multi_label_propositions"] += 1
                for label in info["labels"]:
                    group["label_counts"][label] += 1

    items = _empty_items()
    items_by_model = {model: _empty_items() for model in MODELS}
    for record in assessments:
        model = runs[record["run_id"]][0]["model"]
        for item in ASSESSMENT_ITEMS:
            status = record[item]["status"]
            for table in (items, items_by_model[model]):
                table[item][status] += 1
                table[item]["denominator"] += 1

    return {
        "aggregate_version": AGGREGATE_VERSION,
        "denominators": {
            "episodes": overall["episodes"],
            "propositions": overall["propositions"],
            "assessments": len(assessments),
        },
        "overall": overall,
        "by_model": by_model,
        "assessment_items": items,
        "assessment_items_by_model": items_by_model,
        "notes": [
            "Raw counts with denominators only; no rates are computed.",
            "Multi-label propositions are counted under each label, so "
            "label_counts may sum to more than the proposition denominator.",
            "unknown/not_assessed assessment statuses and episodes without "
            "a success judgment (no_judgment) are not counted as failures.",
            "Task success (task_outcome) and semantic alignment "
            "(assessment_items.semantic_alignment) are separate counts.",
        ],
    }


def _load_records(paths):
    """Load JSON files; each file holds one record object or a list."""
    records = []
    for path in paths:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AggregateError(f"cannot read {path}: {exc}") from exc
        if type(data) is list:
            records.extend(data)
        elif type(data) is dict:
            records.append(data)
        else:
            raise AggregateError(f"{path}: expected a JSON object or list")
    return records


def write_aggregate(output_path, result):
    """Write the aggregate JSON exclusively; never overwrite."""
    path = Path(output_path)
    if not path.parent.is_dir():
        raise AggregateError(f"output directory does not exist: {path.parent}")
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        with path.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    except FileExistsError as exc:
        raise AggregateError(f"output already exists, not overwriting: {path}") from exc
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Aggregate validated episode/assessment records "
        "(counts only; no VLA, LIBERO or GPU)"
    )
    parser.add_argument("--episodes", nargs="+", required=True,
                        help="episode bundle JSON files (object or list per file)")
    parser.add_argument("--assessments", nargs="*", default=[],
                        help="assessment JSON files (object or list per file)")
    parser.add_argument("--output", required=True,
                        help="new output JSON file (must not already exist)")
    args = parser.parse_args(argv)
    try:
        if Path(args.output).exists():
            raise AggregateError(
                f"output already exists, not overwriting: {args.output}"
            )
        result = aggregate_records(
            _load_records(args.episodes), _load_records(args.assessments)
        )
        write_aggregate(args.output, result)
    except AggregateError as exc:
        print(f"aggregate_records: {exc}", file=sys.stderr)
        return 2
    print(
        "STEP34_6_AGGREGATE_OK "
        f"episodes={result['denominators']['episodes']} "
        f"propositions={result['denominators']['propositions']} "
        f"assessments={result['denominators']['assessments']} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
