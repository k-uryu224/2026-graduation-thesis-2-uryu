#!/usr/bin/env python3
"""Step 33-1: inspect existing LIBERO task catalog and BDDL structure.

Read-only with respect to source files. Only writes a new JSON report via --output.
No model loading, LIBERO env creation, or simulation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys


def preview(value, limit=350):
    s = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return s if len(s) <= limit else s[:limit] + "... [truncated]"


def inspect_tree(node, path="$", depth=0, max_depth=4, out=None):
    if out is None:
        out = []
    if len(out) >= 160:
        return out
    if isinstance(node, dict):
        out.append({"path": path, "type": "object", "len": len(node), "keys": list(node.keys())[:35]})
        if depth < max_depth:
            for key, value in list(node.items())[:30]:
                inspect_tree(value, f"{path}.{key}", depth + 1, max_depth, out)
    elif isinstance(node, list):
        out.append({"path": path, "type": "array", "len": len(node),
                    "element_types": dict(Counter(type(x).__name__ for x in node)),
                    "sample": [preview(x, 350) for x in node[:2]]})
        if depth < max_depth and node:
            inspect_tree(node[0], f"{path}[0]", depth + 1, max_depth, out)
    else:
        out.append({"path": path, "type": type(node).__name__, "preview": preview(node, 180)})
    return out


def find_task_arrays(node, path="$", out=None):
    if out is None:
        out = []
    if isinstance(node, dict):
        for key, value in node.items():
            find_task_arrays(value, f"{path}.{key}", out)
    elif isinstance(node, list):
        if len(node) >= 2 and all(isinstance(x, (dict, str)) for x in node):
            out.append({"path": path, "len": len(node), "sample": [preview(x, 600) for x in node[:2]]})
        for idx, value in enumerate(node):
            if isinstance(value, (dict, list)):
                find_task_arrays(value, f"{path}[{idx}]", out)
    return out


def extract_bddl_section(text, name="goal"):
    """Extract a balanced (:goal ...) / (:init ...) block without interpreting predicates."""
    # Ignore ; comments outside quotes when balancing parentheses.
    match = re.search(r"\(\s*:" + re.escape(name) + r"\b", text, re.IGNORECASE)
    if not match:
        return None
    start = match.start()
    depth = 0
    in_quote = False
    escaped = False
    in_comment = False
    for i in range(start, len(text)):
        c = text[i]
        if in_comment:
            if c == "\n":
                in_comment = False
            continue
        if in_quote:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_quote = False
            continue
        if c == ";":
            in_comment = True
        elif c == '"':
            in_quote = True
        elif c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


def collect_bddl(root):
    root = Path(root).expanduser()
    if not root.is_dir():
        return {"root": str(root), "exists": False, "count": 0, "by_suite": {}, "samples": []}
    paths = sorted(root.rglob("*.bddl"))
    suite_counts = Counter()
    samples = []
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
    for suite in suites:
        matching = [p for p in paths if suite in p.parts]
        suite_counts[suite] = len(matching)
        for p in matching[:2]:
            raw = p.read_text(encoding="utf-8", errors="replace")
            samples.append({"suite": suite, "path": str(p), "name": p.name,
                            "goal": extract_bddl_section(raw, "goal"),
                            "init_section_present": extract_bddl_section(raw, "init") is not None})
    return {"root": str(root), "exists": True, "count": len(paths),
            "by_suite": dict(suite_counts), "samples": samples}


def build_report(catalog, bddl_root):
    catalog = Path(catalog).expanduser()
    if not catalog.is_file():
        raise FileNotFoundError(f"CATALOG_NOT_FOUND: {catalog}")
    raw = catalog.read_bytes()
    data = json.loads(raw)
    tree = inspect_tree(data)
    arrays = find_task_arrays(data)
    report = {
        "stage": "step33_1_catalog_structure_only",
        "restrictions": "No VLA inference, no simulations, no new tasks or prompts, no edits to source files",
        "catalog": {"path": str(catalog.resolve()), "sha256": sha256(raw).hexdigest(),
                    "root_type": type(data).__name__, "root_keys": list(data) if isinstance(data, dict) else [],
                    "structure": tree, "candidate_task_arrays": arrays},
        "bddl": collect_bddl(bddl_root),
        "note": "This report does NOT classify A-D or establish 40 task-to-BDDL mappings. Confirm catalog schema before classification.",
    }
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path,
                        default=Path("results/theme2_eval/task_inventory/libero_catalog_v1.json"))
    parser.add_argument("--bddl-root", type=Path,
                        default=Path.home() / "micromamba/envs/actionatlas/lib/python3.12/site-packages/libero/libero/bddl_files")
    parser.add_argument("--output", type=Path,
                        default=Path("results/theme2_eval/classification_feasibility/step33_catalog_audit_v1.json"))
    parser.add_argument("--dry-run", action="store_true", help="Print summary without creating output")
    args = parser.parse_args(argv)
    if not args.dry_run and args.output.exists():
        print(f"OUTPUT_EXISTS_STOP: {args.output}", file=sys.stderr)
        return 2
    report = build_report(args.catalog, args.bddl_root)
    meta = report["catalog"]
    print("CATALOG_SHA256:", meta["sha256"])
    print("CATALOG_ROOT_TYPE:", meta["root_type"])
    print("CATALOG_ROOT_KEYS:", meta["root_keys"])
    print("CATALOG_STRUCTURE:")
    for r in meta["structure"][:35]:
        print(" ", r["path"], r["type"], "len=", r.get("len"),
              "keys=", r.get("keys", ""))
    print("CANDIDATE_TASK_ARRAYS:", len(meta["candidate_task_arrays"]))
    for a in meta["candidate_task_arrays"][:12]:
        print(" ", a["path"], "len=", a["len"], "sample=", a["sample"][:1])
    bddl = report["bddl"]
    print("BDDL_ROOT_EXISTS:", bddl["exists"])
    print("BDDL_COUNT:", bddl["count"])
    print("BDDL_BY_SUITE:", bddl["by_suite"])
    for sample in bddl["samples"][:8]:
        print("BDDL_SAMPLE:", sample["suite"], sample["name"],
              "GOAL=", preview(sample["goal"], 220))
    if args.dry_run:
        print("STEP33_1_DRY_RUN_OK")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        # Exclusive write, even if another process created the path since precheck.
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
            f.write("\n")
        print("REPORT_PATH:", args.output)
        print("STEP33_1_CATALOG_AUDIT_COMPLETE")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"STEP33_1_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
