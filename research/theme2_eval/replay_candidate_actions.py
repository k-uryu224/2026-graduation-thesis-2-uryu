"""Replay recorded LIBERO controls to inspect a failed episode without VLA inference.

This utility supports the SmolVLA baseline only. It recreates LIBERO task
0-based task ID and applies exactly the recorded 7D environment inputs.
Replay is not guaranteed to reproduce an original trajectory; the initial
state and terminal outcome are explicitly checked and reported.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_record(path):
    with Path(path).open(encoding="utf-8") as handle:
        record = json.load(handle)
    meta = record.get("metadata", {})
    if meta.get("suite") != "libero_10" or meta.get("task_id") != 3:
        raise ValueError("Expected LIBERO-10 task 03 result")
    if meta.get("condition") != "base":
        raise ValueError("Only BASE results are supported")
    trajectory = record.get("trajectory", [])
    if not trajectory or len(trajectory) != record.get("steps"):
        raise ValueError("Missing or inconsistent trajectory")
    controls = []
    for index, step in enumerate(trajectory):
        action = np.asarray(step["environment_action_7d"], dtype=np.float32)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise ValueError(f"Invalid 7D action at step {index}")
        controls.append(action)
    initial = meta.get("initial_state", {})
    if "qpos" not in initial or "qvel" not in initial:
        raise ValueError("Initial qpos/qvel missing")
    return record, controls, initial


def images_from_observation(obs):
    pixels = getattr(obs, "pixels", None)
    if pixels is None and isinstance(obs, dict):
        pixels = obs.get("pixels")
    if pixels is None:
        raise ValueError("Observation lacks pixels")
    images = {}
    for key in ("image", "image2"):
        value = pixels.get(key) if isinstance(pixels, dict) else getattr(pixels, key, None)
        if value is None:
            raise ValueError(f"Observation lacks pixels.{key}")
        array = np.asarray(value)
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"Unexpected image shape for {key}: {array.shape}")
        if array.dtype != np.uint8:
            if not np.all(np.isfinite(array)):
                raise ValueError("Non-finite image pixels")
            if array.max() <= 1.0 and array.min() >= 0.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        images[key] = Image.fromarray(array, mode="RGB")
    return images


def sheet(files, output, columns=5):
    if not files:
        raise ValueError("No images for contact sheet")
    with Image.open(files[0]) as example:
        width, height = example.size
    caption_height = 26
    rows = math.ceil(len(files) / columns)
    canvas = Image.new("RGB", (columns * width, rows * (height + caption_height)), "white")
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(files):
        with Image.open(path) as img:
            col, row = index % columns, index // columns
            x, y = col * width, row * (height + caption_height)
            canvas.paste(img.convert("RGB"), (x, y + caption_height))
            draw.text((x + 5, y + 5), path.stem, fill="black")
    canvas.save(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-result", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--interval", type=int, default=10)
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than 0")
    output = Path(args.output_dir)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    record, controls, initial = load_record(args.previous_result)
    atlas = Path.home() / "vla-instruction-transfer-deps" / "action-atlas"
    if not atlas.is_dir():
        raise FileNotFoundError(f"Action Atlas not found: {atlas}")
    sys.path.insert(0, str(atlas))
    from experiments.model_adapters import get_adapter

    adapter = get_adapter("smolvla")
    env = None
    try:
        env, task_desc, _ = adapter.create_env(3, suite="libero_10", resolution=256)
        obs, info = env.reset()
        inner = env.unwrapped if hasattr(env, "unwrapped") else env
        qpos = np.asarray(inner._env.sim.data.qpos).copy()
        qvel = np.asarray(inner._env.sim.data.qvel).copy()
        ref_pos = np.asarray(initial["qpos"])
        ref_vel = np.asarray(initial["qvel"])
        if qpos.shape != ref_pos.shape or qvel.shape != ref_vel.shape:
            raise RuntimeError("Initial qpos/qvel shapes differ; abort replay")
        qpos_diff = float(np.max(np.abs(qpos - ref_pos)))
        qvel_diff = float(np.max(np.abs(qvel - ref_vel)))
        print("INITIAL_QPOS_MAX_DIFF:", qpos_diff, flush=True)
        print("INITIAL_QVEL_MAX_DIFF:", qvel_diff, flush=True)
        if qpos_diff > 1e-6 or qvel_diff > 1e-6:
            raise RuntimeError("Initial state mismatch; abort replay")

        output.mkdir(parents=True)
        frames = output / "frames"
        frames.mkdir()
        saved = {"image": [], "image2": []}

        def capture(step_num, observation):
            for name, img in images_from_observation(observation).items():
                path = frames / f"step_{step_num:03d}_{name}.png"
                img.save(path)
                saved[name].append(path)

        capture(0, obs)
        first_terminal = None
        seen_success = False
        for index, action in enumerate(controls, start=1):
            obs, reward, terminated, truncated, info = env.step(action)
            flag = info.get("is_success", False) if isinstance(info, dict) else False
            seen_success = seen_success or bool(np.asarray(flag).reshape(-1)[0])
            term = bool(np.asarray(terminated).reshape(-1)[0])
            trunc = bool(np.asarray(truncated).reshape(-1)[0])
            if index % args.interval == 0 or index == len(controls) or term or trunc:
                capture(index, obs)
            if term or trunc:
                first_terminal = index
                break

        for key, paths in saved.items():
            sheet(paths, output / f"contact_sheet_{key}.png")
        manifest = {
            "source_result": str(args.previous_result),
            "model": "smolvla",
            "suite": "libero_10",
            "task_id": 3,
            "task_description": task_desc,
            "initial_qpos_max_diff": qpos_diff,
            "initial_qvel_max_diff": qvel_diff,
            "original_success": record.get("success"),
            "original_steps": record.get("steps"),
            "replay_success": seen_success,
            "replayed_steps": first_terminal or len(controls),
            "early_terminal_step": first_terminal,
            "frame_interval": args.interval,
            "saved_images_per_view": {key: len(paths) for key, paths in saved.items()},
            "caution": "Replay equivalence is not guaranteed by initial-state and outcome checks alone.",
        }
        with (output / "replay_manifest.json").open("x", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, ensure_ascii=False)
        print("ORIGINAL_SUCCESS:", record.get("success"))
        print("REPLAY_SUCCESS:", seen_success)
        print("REPLAYED_STEPS:", manifest["replayed_steps"])
        print("SAVED_IMAGES:", sum(len(p) for p in saved.values()))
        print("REPLAY_MANIFEST:", output / "replay_manifest.json")
        print("STEP14_REPLAY_COMPLETE")
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
