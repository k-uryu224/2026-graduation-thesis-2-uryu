"""Collect non-invasive visual diagnostics for one SmolVLA LIBERO BASE episode.

Uses the same task, model, reset path and recorder as step 11.
Saves observation images every N actions and a contact sheet for each view.
Never changes upstream Action Atlas, LeRobot, or LIBERO modules.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from run_candidate_baseline import InitialStateRecorder, catalog_description, validate_summary
from preview_libero_candidates import image_observations, safe_filename


def make_contact_sheet(frames: list[dict], images_dir: Path, output: Path,
                       columns: int = 4) -> None:
    """Arrange a single camera's saved frames chronologically."""
    if not frames:
        raise ValueError("No frames for contact sheet")
    thumb_w, thumb_h, label_h, margin = 256, 256, 24, 6
    rows = math.ceil(len(frames) / columns)
    sheet = Image.new("RGB", (
        columns * (thumb_w + margin) + margin,
        rows * (thumb_h + label_h + margin) + margin,
    ), color=(245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    for index, frame in enumerate(frames):
        image_path = images_dir / frame["filename"]
        with Image.open(image_path) as image:
            thumbnail = image.convert("RGB")
            thumbnail.thumbnail((thumb_w, thumb_h))
            col, row = index % columns, index // columns
            x = margin + col * (thumb_w + margin)
            y = margin + row * (thumb_h + label_h + margin)
            sheet.paste(thumbnail, (x, y + label_h))
        draw.text((x + 3, y + 4), f"step={frame['step']:03d}", fill=(0, 0, 0))
    with output.open("xb") as handle:
        sheet.save(handle, format="PNG")


class VisualDiagnosticRecorder(InitialStateRecorder):
    """Record environment inputs plus snapshots from reset/step observations."""

    def __init__(self, env, image_dir: Path, interval: int):
        super().__init__(env)
        if interval < 1:
            raise ValueError("Snapshot interval must be positive")
        self.image_dir = image_dir
        self.interval = interval
        self.frames = []

    def reset(self, *args, **kwargs):
        result = super().reset(*args, **kwargs)
        self.frames = []
        self.capture(0, result[0], auto_reset_possible=False)
        return result

    def step(self, action):
        result = super().step(action)
        step_index = len(self.records)
        if step_index % self.interval == 0 or self.records[-1]["is_success"]:
            # Some LIBERO implementations auto-reset inside step() on success.
            self.capture(step_index, result[0],
                         auto_reset_possible=bool(self.records[-1]["is_success"]))
        return result

    def capture(self, step: int, obs, auto_reset_possible: bool) -> None:
        images = image_observations(obs)
        if not images:
            raise RuntimeError(f"No RGB observations found at step {step}")
        inner = self.env.envs[0] if hasattr(self.env, "envs") else self.env
        inner = inner.unwrapped if hasattr(inner, "unwrapped") else inner
        sim = inner._env.sim
        qpos = np.asarray(sim.data.qpos, dtype=np.float64).copy()
        qvel = np.asarray(sim.data.qvel, dtype=np.float64).copy()
        for index, (key, rgb) in enumerate(images):
            filename = f"step_{step:03d}_view{index + 1}_{safe_filename(key)}.png"
            with (self.image_dir / filename).open("xb") as handle:
                Image.fromarray(rgb).save(handle, format="PNG")
            self.frames.append({
                "step": step,
                "view_index": index,
                "observation_key": key,
                "filename": filename,
                "qpos": qpos.tolist(),
                "qvel": qvel.tolist(),
                "auto_reset_possible": auto_reset_possible,
            })


def group_contact_sheets(frames: list[dict], images_dir: Path,
                         output_dir: Path) -> list[str]:
    view_ids = sorted({frame["view_index"] for frame in frames})
    results = []
    for view_index in view_ids:
        subset = [frame for frame in frames if frame["view_index"] == view_index]
        output = output_dir / f"contact_sheet_view{view_index + 1}.png"
        make_contact_sheet(subset, images_dir, output)
        results.append(output.name)
    return results


def validate_previous_baseline(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        previous = json.load(handle)
    meta = previous.get("metadata", {})
    if (meta.get("model"), meta.get("suite"), meta.get("task_id"),
            meta.get("condition")) != ("smolvla", "libero_10", 9, "base"):
        raise ValueError("Previous result is not SmolVLA libero_10/9 BASE")
    initial = meta.get("initial_state", {})
    if not initial.get("qpos") or not initial.get("qvel"):
        raise ValueError("Previous result has no initial qpos/qvel")
    return previous


def run(catalog: Path, previous_result: Path, output_dir: Path,
        max_steps: int, interval: int) -> None:
    atlas_root = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas_root.is_dir():
        raise FileNotFoundError(f"Missing Action Atlas directory: {atlas_root}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite: {output_dir}")
    prior = validate_previous_baseline(previous_result)
    desc = catalog_description(catalog, "libero_10", 9)
    if prior["metadata"].get("task_description") != desc:
        raise ValueError("Previous result task description differs from catalog")
    output_dir.mkdir(parents=True, exist_ok=False)
    images_dir = output_dir / "frames"
    images_dir.mkdir(exist_ok=False)

    sys.path.insert(0, str(atlas_root))
    from experiments.model_adapters import get_adapter
    adapter = get_adapter("smolvla")
    env = None
    recorder = None
    try:
        print("MODEL: smolvla", flush=True)
        print("TASK: libero_10 / 9", flush=True)
        print("CONDITION: base (unchanged task description)", flush=True)
        print(f"MAX_STEPS: {max_steps}", flush=True)
        print(f"FRAME_INTERVAL: {interval}", flush=True)
        print(f"OUTPUT_DIRECTORY: {output_dir}", flush=True)
        adapter.load_model(device="cuda:0")
        env, actual_desc, _ = adapter.create_env(
            9, suite="libero_10", resolution=256, max_steps=max_steps,
        )
        if actual_desc != desc:
            raise RuntimeError("Adapter description does not match catalog")
        recorder = VisualDiagnosticRecorder(env, images_dir, interval)
        began = time.perf_counter()
        adapter_return = adapter.run_episode(
            recorder, actual_desc, max_steps=max_steps, seed=42,
        )
        elapsed = time.perf_counter() - began
        summary = recorder.summary()
        validate_summary(summary, max_steps)
        if recorder.initial_state is None:
            raise RuntimeError("No initial-state capture")

        old_initial = prior["metadata"]["initial_state"]
        new_initial = recorder.initial_state
        old_qpos = np.asarray(old_initial["qpos"], dtype=np.float64)
        new_qpos = np.asarray(new_initial["qpos"], dtype=np.float64)
        old_qvel = np.asarray(old_initial["qvel"], dtype=np.float64)
        new_qvel = np.asarray(new_initial["qvel"], dtype=np.float64)
        if old_qpos.shape != new_qpos.shape or old_qvel.shape != new_qvel.shape:
            raise RuntimeError("Initial state shape mismatch with prior BASE trial")
        qpos_max_diff = float(np.max(np.abs(old_qpos - new_qpos)))
        qvel_max_diff = float(np.max(np.abs(old_qvel - new_qvel)))
        sheets = group_contact_sheets(recorder.frames, images_dir, output_dir)
        manifest = {
            "schema_version": 1,
            "purpose": "visual-diagnosis-of-one-base-episode-not-capability-comparison",
            "model": "smolvla",
            "suite": "libero_10",
            "task_id": 9,
            "condition": "base",
            "instruction": desc,
            "prior_result": str(previous_result),
            "prior_steps": prior["steps"],
            "prior_success": prior["success"],
            "new_steps": summary["steps"],
            "new_success": summary["success"],
            "episode_call_seconds": round(elapsed, 4),
            "requested_seed": 42,
            "reset_seed_note": "SmolVLA adapter does not forward a seed to env.reset()",
            "initial_qpos_max_diff_vs_prior": qpos_max_diff,
            "initial_qvel_max_diff_vs_prior": qvel_max_diff,
            "initial_state": new_initial,
            "action_type": summary["action_type"],
            "trajectory": summary["trajectory"],
            "images_subdir": "frames",
            "frames": recorder.frames,
            "contact_sheets": sheets,
            "automatic_reset_on_success_warning": (
                "If success=True, last observation may show the auto-reset scene"
            ),
            "adapter_return_type": type(adapter_return).__name__,
        }
        manifest_path = output_dir / "diagnostic_manifest.json"
        with manifest_path.open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        print("PRIOR_SUCCESS:", prior["success"], flush=True)
        print("DIAGNOSTIC_SUCCESS:", summary["success"], flush=True)
        print("DIAGNOSTIC_STEPS:", summary["steps"], flush=True)
        print("INITIAL_QPOS_MAX_DIFF:", qpos_max_diff, flush=True)
        print("INITIAL_QVEL_MAX_DIFF:", qvel_max_diff, flush=True)
        print("SAVED_IMAGES:", len(recorder.frames), flush=True)
        for sheet in sheets:
            print("CONTACT_SHEET:", output_dir / sheet, flush=True)
        print("DIAGNOSTIC_MANIFEST:", manifest_path, flush=True)
        print("EPISODE_CALL_SECONDS:", round(elapsed, 2), flush=True)
        print("STEP12_VISUAL_DIAGNOSTIC_COMPLETE", flush=True)
    finally:
        try:
            if recorder is not None:
                recorder.close()
            elif env is not None:
                env.close()
        except Exception as exc:
            print("CLOSE_WARNING:", repr(exc), file=sys.stderr, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--previous-result", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=280)
    parser.add_argument("--frame-interval", type=int, default=10)
    args = parser.parse_args()
    if not (1 <= args.max_steps <= 300):
        parser.error("--max-steps must be in [1, 300]")
    if not (1 <= args.frame_interval <= args.max_steps):
        parser.error("--frame-interval must be between 1 and max_steps")
    run(args.catalog, args.previous_result, args.output_dir,
        args.max_steps, args.frame_interval)


if __name__ == "__main__":
    main()
