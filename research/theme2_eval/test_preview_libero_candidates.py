"""CPU-only tests for LIBERO candidate preview helpers."""

import numpy as np

from preview_libero_candidates import (
    catalog_task,
    image_observations,
    normalize_rgb,
    safe_filename,
)


def main():
    image = np.full((256, 256, 3), 90, dtype=np.uint8)
    assert np.array_equal(normalize_rgb(image), image)
    assert normalize_rgb(np.zeros(7)) is None
    chw = np.full((3, 128, 128), 0.5, dtype=np.float32)
    result = normalize_rgb(chw)
    assert result.shape == (128, 128, 3)
    assert result.dtype == np.uint8
    assert result[0, 0, 0] == 128
    print("IMAGE_FORMAT_HANDLING_OK")

    obs = {"pixels": {"image": image, "image2": chw}, "state": np.zeros(7)}
    images = image_observations(obs)
    assert [key for key, _ in images] == ["pixels.image", "pixels.image2"]
    assert safe_filename("pixels.image") == "pixels_image"
    print("OBSERVATION_IMAGE_EXTRACTION_OK")

    catalog = {"task_order_index": 0, "suites": [
        {"name": "libero_goal", "tasks": [
            {"task_id": 3, "instruction": "mock"}
        ]}
    ]}
    assert catalog_task(catalog, "libero_goal", 3)["instruction"] == "mock"
    try:
        catalog_task(catalog, "libero_goal", 4)
    except ValueError:
        pass
    else:
        raise AssertionError("Missing catalog entry was silently accepted")
    print("CATALOG_LOOKUP_VALIDATION_OK")
    print("STEP10_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
