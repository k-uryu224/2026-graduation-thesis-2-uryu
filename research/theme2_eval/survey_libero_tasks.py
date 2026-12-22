"""Inspect LIBERO benchmark metadata without creating environments or loading VLA models.

This program reads task descriptions and raw BDDL goal clauses. The goal excerpts
are source material for research design, not semantic labels or oracle hints.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

DEFAULT_SUITES = ("libero_spatial", "libero_goal", "libero_10", "libero_object")


def extract_goal(text: str) -> str | None:
    """Extract the balanced raw `(:goal ...)` span if it exists."""
    match = re.search(r"\(\s*:goal\b", text, flags=re.IGNORECASE)
    if match is None:
        return None
    depth = 0
    for i in range(match.start(), len(text)):
        char = text[i]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return text[match.start():i + 1].strip()
    return None


def compact(text: str | None, max_chars: int = 170) -> str:
    if text is None:
        return "NOT_AVAILABLE"
    single_line = " ".join(text.split())
    if len(single_line) > max_chars:
        return single_line[:max_chars - 3] + "..."
    return single_line


def build_catalog(suite_names: tuple[str, ...], order_index: int) -> dict:
    # Import only benchmark metadata; do not create MuJoCo environments.
    from libero.libero import benchmark

    available = benchmark.get_benchmark_dict()
    unknown = [name for name in suite_names if name not in available]
    if unknown:
        raise ValueError(f"Unknown LIBERO suite(s): {unknown}. Available: {sorted(available)}")

    catalog = {
        "schema_version": 1,
        "source": "installed LIBERO benchmark metadata and local BDDL files",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_order_index": order_index,
        "suites": [],
    }

    for name in suite_names:
        suite = available[name](task_order_index=order_index)
        rows = []
        for task_id in range(suite.get_num_tasks()):
            task = suite.get_task(task_id)
            bddl_path = Path(suite.get_task_bddl_file_path(task_id))
            goal = None
            read_error = None
            if bddl_path.is_file():
                try:
                    goal = extract_goal(bddl_path.read_text(encoding="utf-8"))
                except (UnicodeError, OSError) as exc:
                    read_error = f"{type(exc).__name__}: {exc}"
            else:
                read_error = "BDDL file not found"
            rows.append({
                "task_id": task_id,
                "name": str(task.name),
                "instruction": str(task.language),
                "instruction_characters": len(str(task.language)),
                "bddl_path": str(bddl_path),
                "bddl_exists": bddl_path.is_file(),
                "raw_bddl_goal": goal,
                "goal_parse_ok": goal is not None,
                "bddl_read_error": read_error,
            })
        catalog["suites"].append({"name": name, "task_count": len(rows), "tasks": rows})
    return catalog


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES))
    parser.add_argument("--task-order-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True, help="New JSON path; existing files are never overwritten")
    args = parser.parse_args()

    if args.output.exists():
        parser.error(f"Refusing to overwrite: {args.output}")
    catalog = build_catalog(tuple(args.suites), args.task_order_index)

    # Write only after metadata extraction completes; never overwrite an existing file.
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(catalog, handle, ensure_ascii=False, indent=2)

    total = 0
    for suite in catalog["suites"]:
        print(f"\n=== {suite['name']} ({suite['task_count']} tasks) ===")
        for row in suite["tasks"]:
            total += 1
            print(f"[{row['task_id']:02d}] {row['instruction']}")
            print(f"     goal: {compact(row['raw_bddl_goal'])}")
            if row["bddl_read_error"]:
                print(f"     BDDL_WARNING: {row['bddl_read_error']}")
    print(f"\nTOTAL_TASKS: {total}")
    print(f"CATALOG_JSON: {args.output.resolve()}")
    print("STEP9_TASK_SURVEY_COMPLETE")


if __name__ == "__main__":
    main()
