"""GPU-free helper tests for LIBERO-Goal scene marker discovery."""

import numpy as np
from audit_goal03_state import matching_entries, state_max_diff


class FakeModel:
    body_names = ("world", "akita_black_bowl_1", "wooden_cabinet_1")
    geom_names = ("table", "wooden_cabinet_1_drawer_handle")
    site_names = ("robot0_grip_site", "unrelated_site")
    joint_names = ("robot0_finger_joint", "cabinet_drawer_joint")
    jnt_qposadr = np.asarray([0, 1])
    nq = 2


class FakeData:
    body_xpos = np.asarray([[0, 0, 0], [0.3, 0.1, 0.2], [0.5, -0.1, 0.1]])
    geom_xpos = np.asarray([[0, 0, 0], [0.45, -0.12, 0.2]])
    site_xpos = np.asarray([[0.2, 0.0, 0.3], [0, 0, 0]])
    qpos = np.asarray([0.05, 0.12])


def main():
    model, data = FakeModel(), FakeData()
    bodies = matching_entries(model, data, "body")
    assert {r["name"] for r in bodies["matches"]} == {"akita_black_bowl_1", "wooden_cabinet_1"}
    assert bodies["matches"][0]["world_xyz"] == [0.3, 0.1, 0.2]
    print("OBJECT_MARKER_SELECTION_OK")

    sites = matching_entries(model, data, "site")
    geoms = matching_entries(model, data, "geom")
    assert sites["matches"][0]["name"] == "robot0_grip_site"
    assert geoms["matches"][0]["name"] == "wooden_cabinet_1_drawer_handle"
    print("EEF_AND_HANDLE_MARKERS_OK")

    joints = matching_entries(model, data, "joint")
    assert joints["matches"][0]["qpos_values"] == [0.05]
    assert joints["matches"][1]["qpos_values"] == [0.12]
    assert abs(state_max_diff([0.0, 0.2], [0.0, 0.3], "qpos") - 0.1) < 1e-10
    try:
        state_max_diff([0.0], [0.0, 0.2], "qvel")
    except ValueError:
        pass
    else:
        raise AssertionError("Shape mismatch was not detected")
    print("JOINT_AND_INITIAL_STATE_VALIDATION_OK")
    print("STEP17_UNIT_TEST_OK")


if __name__ == "__main__":
    main()
