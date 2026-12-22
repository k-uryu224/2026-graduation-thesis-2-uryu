"""Environment-event recording smoke: one model, LIBERO-Spatial Task 0.

Reuses the step 34-3c recording smoke (existing instruction, seed 42,
max 10 steps) with a new output directory, then verifies that every
recorded state carries an ``env_snapshot`` in the common format: entity
identifiers/positions, EEF position, gripper qpos and contact results,
including the direct gripper-object ``check_contact`` call.

Wiring check only: not a capability comparison, and no event thresholds
are fixed or applied here.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from research.reasoning_transfer.recording.env_events import (  # noqa: E402
    extract_snapshot_series)
from research.reasoning_transfer.tools import run_step34_3c_smoke as base  # noqa: E402

OUTPUT_DIR = (REPO_ROOT / "results/theme2_eval/env_event_smoke_v2"
              / "libero_spatial_task0_10step")


def summarize(model: str, base_summary: dict) -> dict:
    episode_path = Path(base_summary["episode_path"])
    bundle = json.loads(episode_path.read_text(encoding="utf-8"))
    series = extract_snapshot_series(bundle["steps"])
    snapshots = [entry["snapshot"] for entry in series]
    gripper_contacts = [c for snap in snapshots if snap
                        for c in snap["contacts"]
                        if c["kind"] == "gripper_object"]
    entities = [e for snap in snapshots if snap for e in snap["entities"]]
    summary = {
        "model": model,
        "suite": base.SUITE,
        "task_id": base.TASK_ID,
        "seed": base.SEED,
        "max_steps": base.MAX_STEPS,
        "episode_path": str(episode_path),
        "steps_recorded": len(bundle["steps"]),
        "snapshot_series_length": len(series),
        "state_indexes": [entry["state_index"] for entry in series],
        "phases": [snap["phase"] if snap else None for snap in snapshots],
        "capture_status_counts": dict(Counter(
            snap["capture_status"] if snap else "missing"
            for snap in snapshots)),
        "excluded_settling_steps_initial": (
            snapshots[0]["excluded_settling_steps"]
            if snapshots and snapshots[0] else None),
        "entity_ids_by_kind": {
            kind: sorted({e["id"] for e in entities if e["kind"] == kind})
            for kind in ("object", "fixture", "site")},
        "entity_status_counts": dict(Counter(e["status"] for e in entities)),
        "objects_of_interest": (snapshots[0]["objects_of_interest"]
                                if snapshots and snapshots[0] else None),
        "eef_status_counts": dict(Counter(
            snap["eef"]["status"] if snap else "missing"
            for snap in snapshots)),
        "eef_sources": sorted({snap["eef"]["source"] for snap in snapshots
                               if snap and snap["eef"]["source"]}),
        "gripper_status_counts": dict(Counter(
            snap["gripper"]["status"] if snap else "missing"
            for snap in snapshots)),
        "gripper_sources": sorted({snap["gripper"]["source"]
                                   for snap in snapshots
                                   if snap and snap["gripper"]["source"]}),
        "gripper_qpos_lengths": sorted({
            len(snap["gripper"]["qpos"]) for snap in snapshots
            if snap and snap["gripper"]["qpos"]}),
        "gripper_object_contact_status_counts": dict(Counter(
            c["status"] for c in gripper_contacts)),
        "gripper_object_contact_values": dict(Counter(
            str(c["contact"]) for c in gripper_contacts)),
        "contact_kind_counts": dict(Counter(
            c["kind"] for snap in snapshots if snap
            for c in snap["contacts"])),
        "relation_status_counts": dict(Counter(
            r["status"] for snap in snapshots if snap
            for r in snap["relations"])),
        "snapshot_keys": sorted({key for snap in snapshots if snap
                                 for key in snap.keys()}),
        "base_summary": base_summary,
    }
    problems = []
    if len(series) != len(bundle["steps"]) + 1:
        problems.append("snapshot series length != steps + 1")
    if any(snap is None for snap in snapshots):
        problems.append("missing env_snapshot in series")
    if summary["eef_status_counts"].get("ok", 0) != len(snapshots):
        problems.append("EEF position not ok in every snapshot")
    if summary["gripper_status_counts"].get("ok", 0) != len(snapshots):
        problems.append("gripper qpos not ok in every snapshot")
    if not gripper_contacts or any(c["status"] != "ok"
                                   for c in gripper_contacts):
        problems.append("direct gripper-object check_contact not ok")
    object_entities = [e for e in entities if e["kind"] == "object"]
    if not object_entities or any(e["position"] is None
                                  for e in object_entities):
        problems.append("object position missing in some snapshot")
    summary["problems"] = problems
    summary["ok"] = not problems
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True,
                        choices=sorted(base.CHECKPOINTS))
    args = parser.parse_args()
    if OUTPUT_DIR.exists() and any(OUTPUT_DIR.iterdir()):
        existing = sorted(p.name for p in OUTPUT_DIR.iterdir())
        # Refuse to overwrite a previous model's smoke output.
        if any(args.model in name for name in existing):
            print(json.dumps({"ok": False, "model": args.model,
                              "error": "output already exists",
                              "existing": existing}, indent=2))
            return 2
    base.OUTPUT_DIR = OUTPUT_DIR
    base_summary = base.run(args.model)
    summary = summarize(args.model, base_summary)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUT_DIR / f"env_event_summary_{args.model}.json"
    with summary_path.open("x", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    printable = {k: v for k, v in summary.items() if k != "base_summary"}
    printable["summary_path"] = str(summary_path)
    print(json.dumps(printable, indent=2, ensure_ascii=False))
    return 0 if summary["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
