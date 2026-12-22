#!/usr/bin/env python3
"""Standard-library-only unit tests for Step 33-2 source-evidence audit."""
from pathlib import Path
import hashlib
import json
import tempfile

import audit_libero_goal_evidence_v1 as m

assert m.tokenize_sexpr('(:goal ; ignored (x)\n (And (In "black bowl" plate_1)))') == [
    '(', ':goal', '(', 'And', '(', 'In', '"black bowl"', 'plate_1', ')', ')', ')'
]
leaves = m.predicate_leaves(m.parse_sexpr("(:goal (And (In a b) (Not (Open c))))"))
assert leaves == [
    {"predicate": "In", "args": ["a", "b"], "negated": False},
    {"predicate": "Open", "args": ["c"], "negated": True},
]
assert m.token_normal_form("(:goal (And\n (In A B)))") == m.token_normal_form("(:goal (and (in a b)))")
print("STEP33_2_BDDL_PARSER_TEST_OK")

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    catalog = root / "catalog.json"
    bddl_root = root / "bddl_files"
    suites = []
    for suite in m.SUITES:
        records = []
        dest = bddl_root / suite
        dest.mkdir(parents=True)
        for i in range(10):
            name = f"test_task_{i}"
            bddl = dest / f"{name}.bddl"
            goal = f"(:goal (And (In obj_{i} region_{i})))"
            bddl.write_text("(define (problem p)\n(:init (On obj table) (Open drawer))\n" + goal + "\n)\n", encoding="utf-8")
            records.append({"task_id": i, "name": name, "instruction": "Do existing task",
                            "bddl_path": str(bddl), "raw_bddl_goal": goal})
        suites.append({"name": suite, "task_count": 10, "tasks": records})
    catalog.write_text(json.dumps({"suites": suites}), encoding="utf-8")
    digest = hashlib.sha256(catalog.read_bytes()).hexdigest()
    report = m.build_report(catalog, bddl_root, digest)
    assert report["counts"]["tasks"] == 40
    assert len(report["tasks"]) == 40
    assert all(all(r["status"] == "NOT_ASSESSED" for r in t["classification_assessments"].values())
               for t in report["tasks"])
    assert all(t["goal_predicate_count"] == 1 for t in report["tasks"])
    assert all(t["init_predicate_count"] == 2 for t in report["tasks"])
    try:
        m.build_report(catalog, bddl_root, "0" * 64)
    except ValueError as exc:
        assert "CATALOG_SHA256_MISMATCH" in str(exc)
    else:
        raise AssertionError("Expected catalog hash guard failure")
    print("STEP33_2_CATALOG_AND_MAPPING_TEST_OK")

    json_out = root / "outputs" / "out.json"
    md_out = root / "outputs" / "out.md"
    args = ["--catalog", str(catalog), "--bddl-root", str(bddl_root),
            "--expected-sha256", digest, "--output-json", str(json_out), "--output-md", str(md_out)]
    assert m.main(args + ["--dry-run"]) == 0
    assert not json_out.exists() and not md_out.exists()
    assert m.main(args) == 0
    assert json_out.is_file() and md_out.is_file()
    assert m.main(args) == 2
    print("STEP33_2_DRY_RUN_AND_OUTPUT_GUARD_TEST_OK")
print("STEP33_2_UNIT_TEST_OK")
