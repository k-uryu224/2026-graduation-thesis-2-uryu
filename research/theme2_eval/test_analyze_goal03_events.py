"""Standard-library-only unit tests for offline Goal03 event analysis."""
from __future__ import annotations

import csv
import hashlib
import json
import tempfile
from pathlib import Path

from analyze_goal03_events import analyze_rows, execute, first_sustained, read_trace


def make_row(step, drawer_qpos, gain, handle, bowl):
    return {
        "step": step,
        "drawer_qpos_m": drawer_qpos,
        "drawer_is_open_libero": drawer_qpos < -0.14,
        "bowl_z_gain_m": gain,
        "distance_gripper_handle_geom_center_min_m": handle,
        "distance_gripper_bowl_site_m": bowl,
    }


def fake_trace():
    return [
        make_row(0, 0., 0., .20, .25),
        make_row(1, -.03, 0., .07, .25),
        make_row(2, -.09, 0., .07, .25),
        make_row(3, -.145, 0., .07, .25),
        make_row(4, -.155, .03, .20, .07),
        make_row(5, -.155, .06, .20, .07),
        make_row(6, -.155, .07, .20, .07),
        make_row(7, -.155, .08, .20, .07),
    ]


def write_csv(path: Path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_events():
    rows = fake_trace()
    result = analyze_rows(rows)
    assert result["first_drawer_open_step_official"] == 3
    assert result["first_near_handle_by_radius_3steps"]["08cm"] == 1
    assert result["first_near_bowl_by_radius_3steps"]["08cm"] == 4
    assert result["first_bowl_lift_by_gain_3steps"]["05cm"] == 5
    assert result["primary_probe_08cm_near_handle_before_bowl"] is True
    assert result["official_drawer_open_before_05cm_sustained_lift"] is True
    assert result["first_drawer_movement_by_qpos"]["qpos_below_0.02"] == 1
    assert first_sustained(rows, lambda r: r["bowl_z_gain_m"] > .10) is None
    print("EVENT_DETECTION_AND_SENSITIVITY_OK")


def test_validation():
    with tempfile.TemporaryDirectory() as d:
        file = Path(d) / "trace.csv"
        rows = fake_trace()
        write_csv(file, rows)
        assert read_trace(file) == rows
        bad = [dict(r) for r in rows]
        bad[4]["step"] = 5
        write_csv(file, bad)
        try:
            read_trace(file)
        except ValueError:
            pass
        else:
            raise AssertionError("Step discontinuity must be rejected")
        bad = [dict(r) for r in rows]
        bad[3]["drawer_is_open_libero"] = False
        write_csv(file, bad)
        try:
            read_trace(file)
        except ValueError:
            pass
        else:
            raise AssertionError("Inconsistent open flag must be rejected")
    print("CSV_SCHEMA_AND_EVENT_FLAG_GUARD_OK")


def test_e2e():
    with tempfile.TemporaryDirectory() as root:
        base = Path(root)
        input_dir = base / "input"
        output_dir = base / "results"
        source = base / "source.json"
        source.write_text('{"original":true}', encoding="utf-8")
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        for model in ("smolvla", "pi05", "xvla"):
            folder = input_dir / model
            folder.mkdir(parents=True)
            write_csv(folder / "state_timeseries.csv", fake_trace())
            manifest = {
                "model": model,
                "suite": "libero_goal", "task_id": 3, "condition": "base",
                "source_result": str(source), "source_sha256": source_hash,
                "replay": {"replayed_success": True, "replayed_steps": 8,
                           "sampled_states": 8, "outcome_and_step_trace_match": True},
            }
            (folder / "metrics_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        execute(input_dir, output_dir)
        payload = json.loads((output_dir / "event_analysis.json").read_text(encoding="utf-8"))
        assert len(payload["results"]) == 3
        assert all(v["source_result_check"] == "source_sha256_match" for v in payload["results"])
        with (output_dir / "event_summary.csv").open(encoding="utf-8", newline="") as f:
            assert len(list(csv.DictReader(f))) == 3
        try:
            execute(input_dir, output_dir)
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing output must be protected")
    print("THREE_MODEL_REPORT_AND_OVERWRITE_GUARD_OK")


if __name__ == "__main__":
    test_events()
    test_validation()
    test_e2e()
    print("STEP19_UNIT_TEST_OK")
