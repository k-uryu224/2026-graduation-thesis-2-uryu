#!/usr/bin/env python3
"""Step 33-2: read-only LIBERO catalog/BDDL evidence inventory.

No VLA, simulator, task modification, prompt generation, or A-D feasibility verdicts.
The output is a source-grounded worksheet for later manual assessment.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from inspect_libero_catalog_v1 import extract_bddl_section

EXPECTED_CATALOG_SHA256 = "078937d9d5866f6311c867567760bb0e155b9199b6fdac895d42f138c1aee143"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
STRUCTURAL_OPS = {"and", "or", "not", "when", "imply", "forall", "exists", ":init", ":goal"}
QUESTIONS = {
    "A": "Can added state/relation information resolve a behaviorally relevant ambiguity not resolved by O and G?",
    "B": "Can added physical constraints change which feasible action is appropriate, apart from learned habits?",
    "C": "Does the original instruction leave a goal/referent unresolved that external inference could resolve?",
    "D": "Are multiple physically feasible action methods consistent with the same target goal, and does guidance distinguish them?",
}


def tokenize_sexpr(source: str) -> list[str]:
    """Tokenize PDDL-like s-expressions, ignoring semicolon comments."""
    out = []
    i = 0
    while i < len(source):
        c = source[i]
        if c.isspace():
            i += 1
        elif c == ";":
            end = source.find("\n", i)
            i = len(source) if end == -1 else end + 1
        elif c in "()":
            out.append(c)
            i += 1
        elif c == '"':
            start = i
            i += 1
            escaped = False
            while i < len(source):
                if escaped:
                    escaped = False
                elif source[i] == "\\":
                    escaped = True
                elif source[i] == '"':
                    i += 1
                    break
                i += 1
            else:
                raise ValueError("Unterminated quote in BDDL")
            out.append(source[start:i])
        else:
            start = i
            while i < len(source) and not source[i].isspace() and source[i] not in "();":
                i += 1
            out.append(source[start:i])
    return out


def parse_sexpr(source: str):
    tokens = tokenize_sexpr(source)
    if not tokens:
        raise ValueError("Empty s-expression")
    idx = 0

    def parse_one():
        nonlocal idx
        if idx >= len(tokens):
            raise ValueError("Unexpected end of s-expression")
        tok = tokens[idx]
        idx += 1
        if tok == "(":
            result = []
            while True:
                if idx >= len(tokens):
                    raise ValueError("Missing closing parenthesis")
                if tokens[idx] == ")":
                    idx += 1
                    return result
                result.append(parse_one())
        if tok == ")":
            raise ValueError("Unexpected closing parenthesis")
        return tok

    tree = parse_one()
    if idx != len(tokens):
        raise ValueError("Trailing data in s-expression")
    return tree


def predicate_leaves(tree) -> list[dict]:
    results = []

    def walk(node, negated=False):
        if not isinstance(node, list) or not node:
            return
        head = str(node[0]).lower() if isinstance(node[0], str) else ""
        if head == "not":
            for child in node[1:]:
                walk(child, not negated)
        elif head in STRUCTURAL_OPS:
            for child in node[1:]:
                walk(child, negated)
        elif isinstance(node[0], str):
            # Predicates may contain nested numeric arguments; preserve them.
            results.append({"predicate": str(node[0]), "args": node[1:], "negated": negated})
        else:
            for child in node:
                walk(child, negated)

    walk(tree)
    return results


def token_normal_form(source: str) -> list[str]:
    return [x.lower() if not x.startswith('"') else x for x in tokenize_sexpr(source)]


def resolve_bddl(path_str: str, suite: str, task_name: str,
                 catalog_file: Path, bddl_root: Path, bddl_index: dict) -> Path:
    raw = Path(path_str).expanduser()
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        candidates.extend((raw, catalog_file.parent / raw,
                           bddl_root / raw, bddl_root / suite / raw.name))
    if not path_str:
        candidates.append(bddl_root / suite / (task_name + ".bddl"))
    found = {p.resolve() for p in candidates if p.is_file()}
    if not found:
        name = raw.name or task_name + ".bddl"
        found.update(bddl_index.get((suite, name), []))
    if len(found) != 1:
        raise ValueError(f"BDDL_RESOLUTION_ERROR suite={suite} name={task_name} path={path_str} matches={len(found)}")
    actual = next(iter(found))
    expected_name = task_name + ".bddl"
    if actual.name != expected_name:
        raise ValueError(f"BDDL_NAME_MISMATCH: {actual.name} != {expected_name}")
    if suite not in actual.parts:
        raise ValueError(f"BDDL_SUITE_MISMATCH: {actual}")
    return actual


def read_goal_and_init(bddl_path: Path, catalog_goal: str) -> dict:
    raw = bddl_path.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    goal = extract_bddl_section(text, "goal")
    init = extract_bddl_section(text, "init")
    if not goal or not init:
        raise ValueError(f"BDDL_SECTION_MISSING: {bddl_path} goal={bool(goal)} init={bool(init)}")
    if not catalog_goal or token_normal_form(goal) != token_normal_form(catalog_goal):
        raise ValueError(f"CATALOG_GOAL_MISMATCH: {bddl_path}")
    goal_leaves = predicate_leaves(parse_sexpr(goal))
    init_leaves = predicate_leaves(parse_sexpr(init))
    if not goal_leaves:
        raise ValueError(f"BDDL_GOAL_NO_PREDICATES: {bddl_path}")
    return {
        "bddl_path_resolved": str(bddl_path),
        "bddl_sha256": sha256(raw).hexdigest(),
        "bddl_goal": goal,
        "bddl_init": init,
        "goal_predicates": goal_leaves,
        "init_predicates": init_leaves,
        "goal_predicate_count": len(goal_leaves),
        "init_predicate_count": len(init_leaves),
        "goal_operator_heads": sorted({x.lower() for x in tokenize_sexpr(goal)
                                       if x.lower() in {"and", "or", "not", "exists", "forall"}}),
    }


def build_report(catalog_file: Path, bddl_root: Path, expected_sha256: str) -> dict:
    catalog_file = catalog_file.expanduser().resolve()
    bddl_root = bddl_root.expanduser().resolve()
    raw = catalog_file.read_bytes()
    actual_sha = sha256(raw).hexdigest()
    if actual_sha != expected_sha256:
        raise ValueError(f"CATALOG_SHA256_MISMATCH expected={expected_sha256} actual={actual_sha}")
    data = json.loads(raw)
    suites = data.get("suites")
    if not isinstance(suites, list) or len(suites) != 4:
        raise ValueError("CATALOG_SCHEMA_ERROR: expected suites array of length 4")
    if not bddl_root.is_dir():
        raise FileNotFoundError(f"BDDL_ROOT_NOT_FOUND: {bddl_root}")
    bddl_index = {}
    for p in bddl_root.rglob("*.bddl"):
        for suite in SUITES:
            if suite in p.parts:
                bddl_index.setdefault((suite, p.name), []).append(p.resolve())
    seen = set()
    tasks = []
    suite_counts = Counter()
    goal_ops = Counter()
    for group in suites:
        suite = group.get("name")
        entries = group.get("tasks")
        if suite not in SUITES or not isinstance(entries, list) or len(entries) != 10:
            raise ValueError(f"CATALOG_SUITE_ERROR suite={suite} tasks={type(entries).__name__}")
        for entry in entries:
            if not isinstance(entry, dict):
                raise ValueError(f"CATALOG_TASK_NOT_OBJECT suite={suite}")
            for field in ("task_id", "name", "instruction", "bddl_path", "raw_bddl_goal"):
                if field not in entry:
                    raise ValueError(f"CATALOG_FIELD_MISSING suite={suite} field={field}")
            identity = (suite, str(entry["task_id"]))
            if identity in seen:
                raise ValueError(f"DUPLICATE_TASK_ID: {identity}")
            seen.add(identity)
            name = entry["name"]
            path = resolve_bddl(entry["bddl_path"], suite, name, catalog_file, bddl_root, bddl_index)
            extracted = read_goal_and_init(path, entry["raw_bddl_goal"])
            for pred in extracted["goal_predicates"]:
                goal_ops[pred["predicate"].lower()] += 1
            tasks.append({
                "suite": suite,
                "task_id": entry["task_id"],
                "name": name,
                "instruction": entry["instruction"],
                "catalog_bddl_path": entry["bddl_path"],
                **extracted,
                "classification_assessments": {
                    label: {"status": "NOT_ASSESSED", "question": question,
                            "information_necessity": "UNVERIFIED",
                            "behavioral_distinguishability": "UNVERIFIED",
                            "behavior_metric": "UNSPECIFIED",
                            "three_model_comparability": "UNVERIFIED"}
                    for label, question in QUESTIONS.items()
                },
            })
            suite_counts[suite] += 1
    if set(suite_counts) != set(SUITES) or len(tasks) != 40:
        raise ValueError(f"CATALOG_TASK_COUNT_ERROR: {dict(suite_counts)} total={len(tasks)}")
    return {
        "stage": "step33_2_source_grounded_evidence_only",
        "catalog_sha256": actual_sha,
        "catalog_path": str(catalog_file),
        "bddl_root": str(bddl_root),
        "counts": {"tasks": len(tasks), "by_suite": dict(suite_counts),
                   "goal_predicates": dict(goal_ops)},
        "interpretation_limit": "BDDL specifies symbolic initial/goal facts, not what is visually observable, information-necessary, physically feasible, or comparable across VLAs.",
        "classification_rules_version": "v1.0 fixed (not modified)",
        "tasks": tasks,
    }


def clean_markdown(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def render_markdown(report: dict) -> str:
    lines = [
        "# Step 33-2: LIBERO 40-task source-evidence inventory",
        "",
        "This is NOT an A-D feasibility verdict. No VLA, simulator or new condition was used.",
        "Fixed classification rules: v1.0. All A-D statuses: NOT_ASSESSED.",
        "",
        f"Catalog SHA-256: `{report['catalog_sha256']}`",
        "",
        "## Index",
        "",
        "| Suite | Task ID | Task name | Goal predicates | Init predicates | A-D |",
        "|---|---:|---|---:|---:|---|",
    ]
    for task in report["tasks"]:
        lines.append("| {suite} | {task_id} | {name} | {goal_predicate_count} | {init_predicate_count} | NOT_ASSESSED |".format(
            **{key: clean_markdown(str(value)) for key, value in task.items()
               if key in ("suite", "task_id", "name", "goal_predicate_count", "init_predicate_count")}
        ))
    lines += ["", "## Source details by task", ""]
    for task in report["tasks"]:
        lines.extend([
            f"### {task['suite']} / {task['task_id']}: {task['name']}",
            "",
            f"- BDDL: `{task['bddl_path_resolved']}`",
            f"- Original instruction: {task['instruction']}",
            f"- Goal predicate count: {task['goal_predicate_count']}",
            f"- Init predicate count: {task['init_predicate_count']}",
            "- Original goal section:",
            "```lisp", task["bddl_goal"], "```", "",
            "- Initial predicates (first 20 of source; not exhaustive):",
        ])
        for pred in task["init_predicates"][:20]:
            lines.append(f"  - `{pred['predicate']}` {pred['args']}")
        lines.append("- Classification questions (not yet judged):")
        for label, question in QUESTIONS.items():
            lines.append(f"  - {label}: {question} **NOT_ASSESSED**")
        lines.extend(["- Required but unavailable from BDDL alone: observable image ambiguity, feasible alternative actions, information-driven behavioral contrast, per-model action capability.", ""])
    lines.extend([
        "## Stop condition", "",
        "Do not score A-D from this report alone. Inspect source evidence and separately justify whether the external information is indispensable; do not infer this from goal predicate count or from a task instruction alone.",
        "Do not run VLA, LIBERO, replay, generate prompts, alter tasks, commit or push.",
        "",
    ])
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path,
                        default=Path("results/theme2_eval/task_inventory/libero_catalog_v1.json"))
    parser.add_argument("--bddl-root", type=Path,
                        default=Path.home() / "micromamba/envs/actionatlas/lib/python3.12/site-packages/libero/libero/bddl_files")
    parser.add_argument("--expected-sha256", default=EXPECTED_CATALOG_SHA256)
    parser.add_argument("--output-json", type=Path,
                        default=Path("results/theme2_eval/classification_feasibility/step33_2_evidence_v1.json"))
    parser.add_argument("--output-md", type=Path,
                        default=Path("results/theme2_eval/classification_feasibility/step33_2_evidence_v1.md"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry_run:
        for path in (args.output_json, args.output_md):
            if path.exists():
                print(f"OUTPUT_EXISTS_STOP: {path}", file=sys.stderr)
                return 2
        if args.output_json.resolve() == args.output_md.resolve():
            raise ValueError("Both output paths must differ")
    report = build_report(args.catalog, args.bddl_root, args.expected_sha256)
    print("STEP33_2_CATALOG_SHA256:", report["catalog_sha256"])
    print("STEP33_2_TASK_COUNT:", report["counts"]["tasks"])
    print("STEP33_2_SUITE_COUNTS:", report["counts"]["by_suite"])
    print("STEP33_2_GOAL_PREDICATE_TYPES:", report["counts"]["goal_predicates"])
    print("STEP33_2_AD_STATUS: NOT_ASSESSED (all 40 tasks x 4 categories)")
    if args.dry_run:
        print("STEP33_2_DRY_RUN_OK")
    else:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        with args.output_json.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        with args.output_md.open("x", encoding="utf-8") as f:
            f.write(render_markdown(report))
        print("STEP33_2_JSON:", args.output_json)
        print("STEP33_2_MD:", args.output_md)
        print("STEP33_2_EVIDENCE_COMPLETE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"STEP33_2_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
