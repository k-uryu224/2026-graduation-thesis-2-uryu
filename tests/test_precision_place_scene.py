from pathlib import Path

import mujoco
import numpy as np

SCENE_DIR = Path(
    "assets/robots/so101/"
    "so_arm101_description/mjcf"
)

BASE_SCENE = (
    SCENE_DIR / "top_grasp_scene.xml"
)

PLACE_SCENE = (
    SCENE_DIR / "precision_place_scene.xml"
)

MARKERS = {
    "precision_target_x_min": (
        [0.250, 0.000, 0.05030],
        [0.001, 0.030, 0.00025],
    ),
    "precision_target_x_max": (
        [0.310, 0.000, 0.05030],
        [0.001, 0.030, 0.00025],
    ),
    "precision_target_y_min": (
        [0.280, -0.030, 0.05030],
        [0.030, 0.001, 0.00025],
    ),
    "precision_target_y_max": (
        [0.280, 0.030, 0.05030],
        [0.030, 0.001, 0.00025],
    ),
}


def geom_id(
    model: mujoco.MjModel,
    name: str,
) -> int:
    result = mujoco.mj_name2id(
        model,
        mujoco.mjtObj.mjOBJ_GEOM,
        name,
    )

    assert result >= 0

    return int(result)


def test_precision_place_scene_is_visual_extension():
    base = mujoco.MjModel.from_xml_path(
        str(BASE_SCENE)
    )

    place = mujoco.MjModel.from_xml_path(
        str(PLACE_SCENE)
    )

    # No robot / state / actuator structure changed.
    assert place.nq == base.nq
    assert place.nv == base.nv
    assert place.nu == base.nu
    assert place.nbody == base.nbody

    # Exactly four visual target geoms were added.
    assert place.ngeom == base.ngeom + 4


def test_precision_target_marker_geometry():
    model = mujoco.MjModel.from_xml_path(
        str(PLACE_SCENE)
    )

    for name, (
        expected_pos,
        expected_size,
    ) in MARKERS.items():
        gid = geom_id(
            model,
            name,
        )

        np.testing.assert_allclose(
            model.geom_pos[gid],
            expected_pos,
            atol=1e-12,
        )

        np.testing.assert_allclose(
            model.geom_size[gid],
            expected_size,
            atol=1e-12,
        )

        assert int(
            model.geom_contype[gid]
        ) == 0

        assert int(
            model.geom_conaffinity[gid]
        ) == 0


def test_target_box_initial_pose_is_unchanged():
    base = mujoco.MjModel.from_xml_path(
        str(BASE_SCENE)
    )

    place = mujoco.MjModel.from_xml_path(
        str(PLACE_SCENE)
    )

    base_body = mujoco.mj_name2id(
        base,
        mujoco.mjtObj.mjOBJ_BODY,
        "target_box",
    )

    place_body = mujoco.mj_name2id(
        place,
        mujoco.mjtObj.mjOBJ_BODY,
        "target_box",
    )

    np.testing.assert_allclose(
        place.body_pos[place_body],
        base.body_pos[base_body],
        atol=1e-12,
    )
