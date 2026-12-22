#!/usr/bin/env python3
"""Standard-library-only smoke tests for Step 33-1 inventory structure audit."""
import importlib.util
import json
from pathlib import Path
import tempfile

MODULE_PATH = Path(__file__).with_name("inspect_libero_catalog_v1.py")
spec = importlib.util.spec_from_file_location("step33audit", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

assert m.extract_bddl_section("(:goal (And (In x y)))") == "(:goal (And (In x y)))"
assert m.extract_bddl_section("(:goal (And ; comment ( )\n (In x y)))") == "(:goal (And ; comment ( )\n (In x y)))"
assert m.extract_bddl_section("(:init (A))") is None
print("STEP33_1_BDDL_BALANCE_TEST_OK")

with tempfile.TemporaryDirectory() as td:
    root = Path(td)
    catalog = root / "catalog.json"
    bddl = root / "bddl_files"
    (bddl / "libero_goal").mkdir(parents=True)
    (bddl / "libero_goal" / "task.bddl").write_text("(:goal (And (In x y)))", encoding="utf-8")
    catalog.write_text(json.dumps({"suites": {"libero_goal": [{"task_id": 0, "text": "abc"}, {"task_id": 1, "text": "def"}]}}), encoding="utf-8")
    report = m.build_report(catalog, bddl)
    assert report["bddl"]["by_suite"]["libero_goal"] == 1
    assert any(a["len"] == 2 for a in report["catalog"]["candidate_task_arrays"])
    assert m.main(["--catalog", str(catalog), "--bddl-root", str(bddl), "--dry-run"]) == 0
    out = root / "out.json"
    assert m.main(["--catalog", str(catalog), "--bddl-root", str(bddl), "--output", str(out)]) == 0
    assert out.exists()
    assert m.main(["--catalog", str(catalog), "--bddl-root", str(bddl), "--output", str(out)]) == 2
print("STEP33_1_OUTPUT_GUARD_TEST_OK")
print("STEP33_1_UNIT_TEST_OK")
