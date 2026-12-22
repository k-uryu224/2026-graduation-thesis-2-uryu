"""Offline analysis of LIBERO-Goal Task 03 replayed BASE state traces.

This script does not load policies, run MuJoCo, or modify prior files.
All thresholds except LIBERO's drawer-open criterion are exploratory,
predeclared measurement conventions and NOT validated action-intent labels.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODELS = ("smolvla", "pi05", "xvla")
REQUIRED = (
    "step", "drawer_qpos_m", "drawer_is_open_libero", "bowl_z_gain_m",
    "distance_gripper_bowl_site_m", "distance_gripper_handle_geom_center_min_m",
)
DRAWER_FULLY_OPEN_QPOS = -0.14  # LIBERO WoodenCabinet, verified in step 17
# The following values are sensitivity probes, not ground-truth contact criteria.
NEAR_RADII_M = (0.06, 0.08, 0.10)
LIFT_GAINS_M = (0.02, 0.05, 0.10)
DRAWER_MOTION_QPOS = (-0.01, -0.02, -0.04)
DWELL_STEPS = 3


def _boolean(s: str, field: str) -> bool:
    if s not in ("True", "False"):
        raise ValueError(f"Invalid {field}: {s!r}")
    return s == "True"


def read_trace(csv_path: Path) -> list[dict]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Missing or duplicated CSV header")
        absent = set(REQUIRED) - set(reader.fieldnames)
        if absent:
            raise ValueError(f"Missing trace columns: {sorted(absent)}")
        rows = []
        for expected, source in enumerate(reader):
            if None in source:
                raise ValueError(f"Extra CSV columns at row {expected}")
            try:
                step = int(source["step"])
            except (TypeError, ValueError) as e:
                raise ValueError(f"Invalid step at row {expected}") from e
            if step != expected:
                raise ValueError(f"Nonconsecutive step: expected {expected}, got {step}")
            row = {"step": step}
            for col in REQUIRED[1:]:
                if col == "drawer_is_open_libero":
                    row[col] = _boolean(source[col], col)
                else:
                    try:
                        val = float(source[col])
                    except (ValueError, TypeError) as e:
                        raise ValueError(f"Invalid {col} at step {step}") from e
                    if not math.isfinite(val):
                        raise ValueError(f"Nonfinite {col} at step {step}")
                    row[col] = val
            if row["distance_gripper_bowl_site_m"] < 0 or row["distance_gripper_handle_geom_center_min_m"] < 0:
                raise ValueError("Negative distance")
            # The CSV and the known LIBERO definition must agree.
            if row["drawer_is_open_libero"] != (row["drawer_qpos_m"] < DRAWER_FULLY_OPEN_QPOS):
                raise ValueError(f"Inconsistent drawer-open state at step {step}")
            rows.append(row)
    if not rows:
        raise ValueError("Empty trace")
    return rows


def first_sustained(rows: list[dict], predicate, consecutive: int = DWELL_STEPS):
    """First step of a run of `consecutive` TRUE samples, else None."""
    if consecutive < 1:
        raise ValueError("consecutive must be positive")
    run = 0
    for row in rows:
        run = run + 1 if predicate(row) else 0
        if run >= consecutive:
            return row["step"] - consecutive + 1
    return None


def _first(rows, predicate):
    return next((r["step"] for r in rows if predicate(r)), None)


def analyze_rows(rows: list[dict]) -> dict:
    """Descriptive events only. Distance-to-center is not contact/grasp."""
    first_open = _first(rows, lambda r: r["drawer_qpos_m"] < DRAWER_FULLY_OPEN_QPOS)
    handle_firsts = {
        f"{int(rad * 100):02d}cm": first_sustained(
            rows, lambda r, rad=rad: r["distance_gripper_handle_geom_center_min_m"] <= rad
        ) for rad in NEAR_RADII_M
    }
    bowl_firsts = {
        f"{int(rad * 100):02d}cm": first_sustained(
            rows, lambda r, rad=rad: r["distance_gripper_bowl_site_m"] <= rad
        ) for rad in NEAR_RADII_M
    }
    lift_firsts = {
        f"{int(gain * 100):02d}cm": first_sustained(
            rows, lambda r, gain=gain: r["bowl_z_gain_m"] >= gain
        ) for gain in LIFT_GAINS_M
    }
    motion_firsts = {
        f"qpos_below_{abs(q):.2f}": _first(rows, lambda r, q=q: r["drawer_qpos_m"] < q)
        for q in DRAWER_MOTION_QPOS
    }
    primary_handle = handle_firsts["08cm"]
    primary_bowl = bowl_firsts["08cm"]
    primary_lift = lift_firsts["05cm"]
    return {
        "first_drawer_open_step_official": first_open,
        "minimum_drawer_qpos_m": min(r["drawer_qpos_m"] for r in rows),
        "maximum_bowl_z_gain_m": max(r["bowl_z_gain_m"] for r in rows),
        "minimum_handle_center_distance_m": min(r["distance_gripper_handle_geom_center_min_m"] for r in rows),
        "minimum_bowl_site_distance_m": min(r["distance_gripper_bowl_site_m"] for r in rows),
        "first_near_handle_by_radius_3steps": handle_firsts,
        "first_near_bowl_by_radius_3steps": bowl_firsts,
        "first_bowl_lift_by_gain_3steps": lift_firsts,
        "first_drawer_movement_by_qpos": motion_firsts,
        "primary_probe_08cm_near_handle_before_bowl": (
            None if primary_handle is None or primary_bowl is None else primary_handle < primary_bowl
        ),
        "official_drawer_open_before_05cm_sustained_lift": (
            None if first_open is None or primary_lift is None else first_open < primary_lift
        ),
        "has_official_drawer_open_event": first_open is not None,
        "has_05cm_sustained_lift_proxy": primary_lift is not None,
        "sampled_states": len(rows),
    }


def read_model(input_dir: Path, model: str) -> dict:
    folder = input_dir / model
    manifest_path = folder / "metrics_manifest.json"
    csv_path = folder / "state_timeseries.csv"
    with manifest_path.open(encoding="utf-8") as f:
        manifest = json.load(f)
    expected = {"model": model, "suite": "libero_goal", "task_id": 3, "condition": "base"}
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"{model}: unexpected {field}={manifest.get(field)!r}")
    replay = manifest.get("replay") or {}
    if replay.get("outcome_and_step_trace_match") is not True:
        raise ValueError(f"{model}: replay not verified against source result")
    rows = read_trace(csv_path)
    if replay.get("sampled_states") != len(rows):
        raise ValueError(f"{model}: sampled state count mismatch")
    if replay.get("replayed_steps") not in (len(rows) - 1, len(rows)):
        raise ValueError(f"{model}: invalid replay step count")
    source = Path(manifest.get("source_result", ""))
    source_check = "source_unavailable"
    if source.is_file():
        actual_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual_hash != manifest.get("source_sha256"):
            raise ValueError(f"{model}: source result sha256 mismatch")
        source_check = "source_sha256_match"
    metrics = analyze_rows(rows)
    return {
        "model": model,
        "source_trace": str(csv_path),
        "source_trace_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
        "source_manifest": str(manifest_path),
        "source_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "source_result_check": source_check,
        "replayed_success": replay.get("replayed_success"),
        "replayed_steps": replay.get("replayed_steps"),
        "metrics": metrics,
    }


def execute(input_dir: Path, output_dir: Path):
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    results = [read_model(input_dir, model) for model in MODELS]
    # Verify every source and calculate all metrics before writing any file.
    payload = {
        "schema_version": 1,
        "task": "libero_goal / 3",
        "condition": "BASE",
        "exploratory_event_rules": {
            "drawer_open": "drawer_qpos_m < -0.14 (LIBERO-defined)",
            "drawer_motion_probes": ["qpos < -0.01", "qpos < -0.02", "qpos < -0.04"],
            "near_distance_radii_m": NEAR_RADII_M,
            "lift_gain_thresholds_m": LIFT_GAINS_M,
            "consecutive_sample_requirement": DWELL_STEPS,
        },
        "limitations": [
            "Only BASE behavior; no evidence of using external reasoning information.",
            "All non-LIBERO thresholds are exploratory and require independent validation.",
            "Site/geom-center distances are not contact distances; proximity is not intent.",
            "Bowl height increase is not proof of stable grasp.",
            "LIBERO auto-resets after terminal success; terminal post-action state is absent.",
            "Replayed outcome/step flags match sources but full state trajectory identity is unverified.",
            "Three models each have one trial; no success-rate or statistical inference.",
        ],
        "results": results,
    }
    output_dir.mkdir(parents=True)
    with (output_dir / "event_analysis.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    cols = (
        "model", "replayed_success", "replayed_steps", "first_drawer_open_step_official",
        "minimum_drawer_qpos_m", "maximum_bowl_z_gain_m", "minimum_handle_center_distance_m",
        "minimum_bowl_site_distance_m", "first_handle_near_08cm_3steps",
        "first_bowl_near_08cm_3steps", "first_lift_05cm_3steps",
        "handle_near_before_bowl_near_08cm", "drawer_open_before_lift_05cm",
    )
    with (output_dir / "event_summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for item in results:
            m = item["metrics"]
            writer.writerow({
                "model": item["model"], "replayed_success": item["replayed_success"],
                "replayed_steps": item["replayed_steps"],
                "first_drawer_open_step_official": m["first_drawer_open_step_official"],
                "minimum_drawer_qpos_m": m["minimum_drawer_qpos_m"],
                "maximum_bowl_z_gain_m": m["maximum_bowl_z_gain_m"],
                "minimum_handle_center_distance_m": m["minimum_handle_center_distance_m"],
                "minimum_bowl_site_distance_m": m["minimum_bowl_site_distance_m"],
                "first_handle_near_08cm_3steps": m["first_near_handle_by_radius_3steps"]["08cm"],
                "first_bowl_near_08cm_3steps": m["first_near_bowl_by_radius_3steps"]["08cm"],
                "first_lift_05cm_3steps": m["first_bowl_lift_by_gain_3steps"]["05cm"],
                "handle_near_before_bowl_near_08cm": m["primary_probe_08cm_near_handle_before_bowl"],
                "drawer_open_before_lift_05cm": m["official_drawer_open_before_05cm_sustained_lift"],
            })
    for item in results:
        m = item["metrics"]
        print(f"MODEL={item['model']} SUCCESS={item['replayed_success']} "
              f"DRAWER_OPEN_STEP={m['first_drawer_open_step_official']} "
              f"HANDLE_NEAR_08CM_STEP={m['first_near_handle_by_radius_3steps']['08cm']} "
              f"BOWL_NEAR_08CM_STEP={m['first_near_bowl_by_radius_3steps']['08cm']} "
              f"LIFT_05CM_STEP={m['first_bowl_lift_by_gain_3steps']['05cm']}")
        print("SOURCE_CHECK:", item["model"], item["source_result_check"])
    print("EVENT_ANALYSIS_JSON:", output_dir / "event_analysis.json")
    print("EVENT_SUMMARY_CSV:", output_dir / "event_summary.csv")
    print("STEP19_OFFLINE_EVENT_ANALYSIS_COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    execute(args.input_dir, args.output_dir)


if __name__ == "__main__":
    main()
