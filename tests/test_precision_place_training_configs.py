import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_json(relative_path: str) -> dict:
    return json.loads((ROOT / relative_path).read_text(encoding="utf-8"))


def normalize_v2_to_v1(config: dict, *, model: str) -> dict:
    normalized = deepcopy(config)
    normalized["dataset"]["repo_id"] = "local/so101_precision_place_train_v1_60eps"

    if model == "smolvla":
        normalized["dataset"]["root"] = (
            "results/lerobot_datasets/so101_precision_place_train_v1_60eps"
        )
        normalized["output_dir"] = "outputs/train/smolvla_precision_place_v1"
        normalized["job_name"] = "smolvla_precision_place_v1"
    elif model == "pi05":
        normalized["dataset"]["root"] = str(
            ROOT / "results/lerobot_datasets/so101_precision_place_train_v1_60eps"
        )
        normalized["output_dir"] = "outputs/train/pi05_precision_place_v1"
        normalized["job_name"] = "pi05_precision_place_v1"
    else:
        raise ValueError(model)

    return normalized


def test_smolvla_precision_place_v2_only_changes_dataset_and_identity_fields():
    v1 = load_json("configs/training/smolvla_precision_place_v1.json")
    v2 = load_json("configs/training/smolvla_precision_place_v2_no_msaa.json")

    assert v2["dataset"]["repo_id"] == "local/so101_precision_place_train_v2_no_msaa_60eps"
    assert v2["dataset"]["root"] == (
        "results/lerobot_datasets/so101_precision_place_train_v2_no_msaa_60eps"
    )
    assert v2["output_dir"] == "outputs/train/smolvla_precision_place_v2_no_msaa"
    assert v2["job_name"] == "smolvla_precision_place_v2_no_msaa"

    assert normalize_v2_to_v1(v2, model="smolvla") == v1


def test_pi05_precision_place_v2_only_changes_dataset_and_identity_fields():
    v1 = load_json("configs/training/pi05_precision_place_v1.json")
    v2 = load_json("configs/training/pi05_precision_place_v2_no_msaa.json")

    assert v2["dataset"]["repo_id"] == "local/so101_precision_place_train_v2_no_msaa_60eps"
    assert v2["dataset"]["root"] == str(
        ROOT / "results/lerobot_datasets/so101_precision_place_train_v2_no_msaa_60eps"
    )
    assert v2["output_dir"] == "outputs/train/pi05_precision_place_v2_no_msaa"
    assert v2["job_name"] == "pi05_precision_place_v2_no_msaa"

    assert normalize_v2_to_v1(v2, model="pi05") == v1


def test_precision_place_v2_training_conditions_remain_fair_to_v1():
    smolvla = load_json("configs/training/smolvla_precision_place_v2_no_msaa.json")
    pi05 = load_json("configs/training/pi05_precision_place_v2_no_msaa.json")

    assert smolvla["steps"] == 30000
    assert smolvla["batch_size"] == 16
    assert smolvla["seed"] == 20260920
    assert smolvla["optimizer"]["lr"] == 0.0001
    assert smolvla["policy"]["freeze_vision_encoder"] is True
    assert smolvla["policy"]["train_expert_only"] is True
    assert smolvla["rename_map"] == {
        "observation.images.top": "observation.images.camera1",
        "observation.images.wrist": "observation.images.camera2",
    }

    assert pi05["steps"] == 30000
    assert pi05["batch_size"] == 16
    assert pi05["seed"] == 20260920
    assert pi05["optimizer"]["lr"] == 2.5e-05
    assert pi05["policy"]["dtype"] == "bfloat16"
    assert pi05["policy"]["gradient_checkpointing"] is True
    assert pi05["policy"]["compile_model"] is True
    assert pi05["policy"]["freeze_vision_encoder"] is True
    assert pi05["policy"]["train_expert_only"] is True


def test_precision_place_v2_dataset_lock_exists():
    lock_path = ROOT / "configs/training/locks/precision_place_train_v2_no_msaa_60eps_tree.sha256"
    text = lock_path.read_text(encoding="utf-8").strip()

    digest, target = text.split(maxsplit=1)

    assert len(digest) == 64
    assert target == "so101_precision_place_train_v2_no_msaa_60eps.tree"
