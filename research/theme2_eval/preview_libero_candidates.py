"""Preview fixed LIBERO candidate initial scenes without loading VLA models.

Read-only against Action Atlas, LeRobot, and LIBERO. Creates new PNG/JSON
artifacts in a non-existing output directory; never overwrites prior results.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image


CANDIDATES = (
    ("libero_goal", 3),
    ("libero_goal", 5),
    ("libero_10", 3),
    ("libero_10", 6),
    ("libero_10", 9),
)


def catalog_task(catalog: dict, suite_name: str, task_id: int) -> dict:
    if catalog.get("task_order_index") != 0:
        raise ValueError("Expected catalog task_order_index=0")
    for suite in catalog.get("suites", []):
        if suite.get("name") == suite_name:
            for task in suite.get("tasks", []):
                if task.get("task_id") == task_id:
                    return task
            break
    raise ValueError(f"Task absent from catalog: {suite_name}/{task_id}")


def normalize_rgb(value) -> np.ndarray | None:
    """Return uint8 RGB HWC for image-like observations; otherwise None."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return None
    if array.ndim != 3:
        return None
    if array.shape[-1] in (3, 4) and min(array.shape[:2]) >= 64:
        array = array[..., :3]
    elif array.shape[0] in (3, 4) and min(array.shape[1:]) >= 64:
        array = np.moveaxis(array[:3], 0, -1)
    else:
        return None
    if not np.issubdtype(array.dtype, np.number):
        return None
    if not np.all(np.isfinite(array)):
        raise ValueError("Non-finite pixel values")
    array = array.astype(np.float32)
    if array.min() >= -0.001 and array.max() <= 1.001:
        array *= 255
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def image_observations(observation) -> list[tuple[str, np.ndarray]]:
    found = []

    def walk(value, label):
        if isinstance(value, Mapping):
            for key, child in value.items():
                walk(child, f"{label}.{key}" if label else str(key))
        else:
            image = normalize_rgb(value)
            if image is not None:
                found.append((label, image))

    walk(observation, "")
    return found


def safe_filename(label: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_")
    return (stem or "image")[:75]


def preview(catalog_path: Path, output_dir: Path, resolution: int, seed: int) -> None:
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Missing catalog: {catalog_path}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing directory: {output_dir}")
    with catalog_path.open(encoding="utf-8") as f:
        catalog = json.load(f)
    expected = {(suite, task_id): catalog_task(catalog, suite, task_id)
                for suite, task_id in CANDIDATES}

    # Import here: unit tests do not need MuJoCo or LIBERO.
    from libero.libero import benchmark
    from lerobot.envs.libero import LiberoEnv

    available = benchmark.get_benchmark_dict()
    output_dir.mkdir(parents=True, exist_ok=False)
    rows = []

    for suite_name, task_id in CANDIDATES:
        print(f"TASK_START: {suite_name}/{task_id}", flush=True)
        suite = available[suite_name](task_order_index=0)
        task = suite.get_task(task_id)
        desc = str(task.language)
        original = expected[(suite_name, task_id)]["instruction"]
        if desc != original:
            raise RuntimeError(
                f"Catalog/runner instruction mismatch: {suite_name}/{task_id}: "
                f"{original!r} != {desc!r}"
            )

        env = None
        try:
            env = LiberoEnv(
                task_suite=suite,
                task_id=task_id,
                task_suite_name=suite_name,
                obs_type="pixels_agent_pos",
                observation_width=resolution,
                observation_height=resolution,
                init_states=True,
                episode_index=0,
            )
            before_index = int(env.init_state_id)
            obs, _ = env.reset(seed=seed)
            after_index = int(env.init_state_id)
            sim = env._env.sim
            qpos = np.asarray(sim.data.qpos).copy()
            qvel = np.asarray(sim.data.qvel).copy()
            images = image_observations(obs)
            if not images:
                raise RuntimeError(
                    f"No RGB images found for {suite_name}/{task_id}; "
                    f"observation type={type(obs).__name__}"
                )

            outputs = []
            for n, (key, rgb) in enumerate(images):
                filename = f"{suite_name}_task{task_id:02d}_view{n + 1}_{safe_filename(key)}.png"
                path = output_dir / filename
                Image.fromarray(rgb, mode="RGB").save(path)
                outputs.append({
                    "observation_key": key,
                    "filename": filename,
                    "shape_hwc": list(rgb.shape),
                })

            rows.append({
                "suite": suite_name,
                "task_id": task_id,
                "instruction": desc,
                "raw_bddl_goal": expected[(suite_name, task_id)].get("raw_bddl_goal"),
                "initial_state_index_before_reset": before_index,
                "initial_state_index_after_reset": after_index,
                "reset_seed": seed,
                "qpos": qpos.astype(float).tolist(),
                "qvel": qvel.astype(float).tolist(),
                "qpos_sha256": hashlib.sha256(qpos.tobytes()).hexdigest(),
                "images": outputs,
            })
            print(
                f"TASK_OK: {suite_name}/{task_id} "
                f"views={len(outputs)} index={before_index}->{after_index}",
                flush=True,
            )
        finally:
            if env is not None:
                env.close()

    payload = {
        "schema_version": 1,
        "purpose": "initial-scene-preview-only (no policy inference or task rollout)",
        "catalog_source": str(catalog_path),
        "task_order_index": 0,
        "episode_index": 0,
        "reset_seed": seed,
        "resolution": resolution,
        "tasks": rows,
    }
    with (output_dir / "preview_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print(f"PREVIEW_TASKS: {len(rows)}", flush=True)
    print(f"PREVIEW_IMAGES: {sum(len(row['images']) for row in rows)}", flush=True)
    print(f"PREVIEW_MANIFEST: {output_dir / 'preview_manifest.json'}", flush=True)
    print("STEP10_SCENE_PREVIEW_COMPLETE", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.resolution < 64 or args.resolution > 1024:
        parser.error("resolution must be in [64, 1024]")
    preview(args.catalog, args.output_dir, args.resolution, args.seed)


if __name__ == "__main__":
    main()
