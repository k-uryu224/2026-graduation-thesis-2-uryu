"""Fast CPU-only checks for step 14 replay helpers."""

import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from replay_candidate_actions import images_from_observation, load_record, sheet


class DummyObservation:
    pixels = {
        "image": np.zeros((6, 8, 3), dtype=np.uint8),
        "image2": np.ones((6, 8, 3), dtype=np.float32),
    }


def main():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        record = {
            "metadata": {
                "suite": "libero_10", "task_id": 3, "condition": "base",
                "initial_state": {"qpos": [0.0, 1.0], "qvel": [0.0, 0.0]},
            },
            "steps": 2, "success": False,
            "trajectory": [
                {"environment_action_7d": [0.0] * 7},
                {"environment_action_7d": [1.0] * 7},
            ],
        }
        input_path = folder / "episode.json"
        input_path.write_text(json.dumps(record), encoding="utf-8")
        loaded, actions, initial = load_record(input_path)
        assert len(actions) == 2 and actions[0].shape == (7,)
        assert initial["qpos"] == [0.0, 1.0]
        print("ACTION_RECORD_VALIDATION_OK")

        record["trajectory"][0]["environment_action_7d"] = [0.0] * 20
        input_path.write_text(json.dumps(record), encoding="utf-8")
        try:
            load_record(input_path)
            raise AssertionError("Should reject non-7D action")
        except ValueError:
            pass
        print("INVALID_ACTION_REJECTED_OK")

        images = images_from_observation(DummyObservation())
        assert set(images) == {"image", "image2"}
        assert images["image"].size == (8, 6)
        assert images["image2"].getpixel((0, 0)) == (255, 255, 255)
        paths = []
        for idx in range(2):
            path = folder / f"step_{idx:03d}_image.png"
            images["image"].save(path)
            paths.append(path)
        sheet(paths, folder / "sheet.png")
        with Image.open(folder / "sheet.png") as result:
            assert result.size == (40, 32)
        print("IMAGE_AND_SHEET_OK")
        print("STEP14_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
