from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def read_text(relative_path: str) -> str:
    return (ROOT / relative_path).read_text(encoding="utf-8")


def test_protocol_defaults_are_precision_place_v1():
    protocol = yaml.safe_load(read_text("configs/evaluation/precision_place_v1.yaml"))
    task = yaml.safe_load(read_text("configs/task/precision_place.yaml"))["task"]

    assert protocol["positions"]["ordered_x_m"] == [
        0.220,
        0.230,
        0.240,
        0.250,
        0.260,
    ]
    assert protocol["policy_noise_seeds"] == [
        20260920,
        20260921,
        20260922,
        20260923,
        20260924,
    ]
    assert protocol["rollout"]["frames"] == 406
    assert protocol["rollout"]["fps"] == 30
    assert protocol["variations"]["ids"] == [f"v{i:02d}" for i in range(20)]
    assert task["instruction"] == "Place the object inside the target region."


def test_position_type_uses_required_labels():
    source = read_text("scripts/precision_place_eval_common.py")

    assert 'return "training"' in source
    assert 'return "unseen_interpolation"' in source
    assert '"train_anchor"' not in source


def test_trial_columns_use_precision_place_metrics():
    source = read_text("scripts/precision_place_eval_common.py")

    for metric_name in [
        "benchmark_version",
        "contained",
        "released",
        "stable",
        "stable_duration_s",
        "final_x_error_mm",
        "final_y_error_mm",
        "final_xy_error_mm",
        "final_yaw_error_deg",
        "post_release_xy_excursion_mm",
    ]:
        assert metric_name in source

    for old_pick_metric in [
        "initial_object_z_m",
        "final_lift_m",
        "max_lift_m",
        "maximum_hold_frames",
    ]:
        assert old_pick_metric not in source


def test_common_runner_delegates_success_to_precision_adapter():
    source = read_text("scripts/precision_place_eval_common.py")

    assert "build_task_adapter(task=task, resources=resources)" in source
    assert "task_adapter.finalize()" in source
    assert "contained_released_stable" in source


def test_smolvla_uses_camera_rename_map():
    source = read_text("scripts/evaluate_smolvla_precision_place_v1.py")

    assert '"observation.images.top": "observation.images.camera1"' in source
    assert '"observation.images.wrist": "observation.images.camera2"' in source
    assert "outputs/train/smolvla_precision_place_v1/checkpoints/030000/pretrained_model" in source


def test_pi05_uses_same_resolved_checkpoint_for_policy_and_processors():
    source = read_text("scripts/evaluate_pi05_precision_place_v1.py")

    assert "outputs/train/pi05_precision_place_v1/checkpoints/030000/pretrained_model" in source
    assert "PI05Policy.from_pretrained(str(config.checkpoint))" in source
    assert "checkpoint=config.checkpoint" in source


def test_precision_runner_does_not_keep_old_pick_instruction():
    for relative_path in [
        "scripts/precision_place_eval_common.py",
        "scripts/evaluate_smolvla_precision_place_v1.py",
        "scripts/evaluate_pi05_precision_place_v1.py",
    ]:
        source = read_text(relative_path)
        assert "Pick up the object." not in source


def test_entrypoints_set_cublas_workspace_before_common_import():
    for relative_path in [
        "scripts/evaluate_smolvla_precision_place_v1.py",
        "scripts/evaluate_pi05_precision_place_v1.py",
    ]:
        source = read_text(relative_path)
        cublas_index = source.index('os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")')
        common_index = source.index("precision_place_eval_common")

        assert cublas_index < common_index


def test_deterministic_inference_flags_are_enabled():
    source = read_text("scripts/precision_place_eval_common.py")

    assert 'os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")' in source
    assert "def configure_deterministic_inference()" in source
    assert "torch.use_deterministic_algorithms(True)" in source
    assert "torch.backends.cudnn.benchmark = False" in source
    assert "torch.backends.cudnn.deterministic = True" in source
    assert "warn_only=True" not in source
    assert "configure_deterministic_inference()" in source


def test_rollout_seed_function_seeds_python_numpy_and_torch():
    source = read_text("scripts/precision_place_eval_common.py")

    assert "def seed_rollout_rngs(seed: int)" in source
    assert "random.seed(int(seed))" in source
    assert "np.random.seed(int(seed) % (2**32 - 1))" in source
    assert "torch.manual_seed(int(seed))" in source
    assert "torch.cuda.manual_seed_all(int(seed))" in source
    assert "seed_rollout_rngs(int(noise_seed))" in source
    assert "noise_generator.manual_seed(int(noise_seed))" in source


def test_manifest_contains_deterministic_metadata():
    source = read_text("scripts/precision_place_eval_common.py")

    assert '"model_state_sha256": loaded_model_state_sha256' in source
    assert '"deterministic_inference": True' in source
    assert '"global_rng_seeded_per_rollout": True' in source
    assert '"torch_deterministic_algorithms": True' in source
    assert '"cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")' in source


def test_trial_fingerprints_are_saved():
    source = read_text("scripts/precision_place_eval_common.py")
    smolvla_source = read_text("scripts/evaluate_smolvla_precision_place_v1.py")
    pi05_source = read_text("scripts/evaluate_pi05_precision_place_v1.py")

    for fingerprint_name in [
        "model_state_sha256",
        "first_observation_state_sha256",
        "first_observation_top_sha256",
        "first_observation_wrist_sha256",
        "first_preprocessed_batch_sha256",
        "first_chunk_noise_sha256",
        "first_raw_action_chunk_sha256",
        "first_action_chunk_sha256",
    ]:
        assert fingerprint_name in source

    assert "common.model_state_sha256(policy)" in smolvla_source
    assert "common.model_state_sha256(policy)" in pi05_source
    assert 'observation["observation.state"]' in source
    assert 'camera_key="top"' in source
    assert 'camera_key="wrist"' in source
    assert "nested_sha256(batch)" in source
    assert "first_chunk_noise_sha256" in source
    assert "first_raw_action_chunk_sha256" in source
    assert "first_action_chunk_sha256" in source
    assert "tensor_sha256(chunk_noise)" in source
    assert "tensor_sha256(raw_chunk)" in source
    assert "numpy_sha256(active_chunk)" in source


def test_model_state_fingerprint_hashes_names_dtypes_shapes_and_bytes():
    source = read_text("scripts/precision_place_eval_common.py")

    assert "def model_state_sha256(policy: Any) -> str:" in source
    assert "policy.named_parameters()" in source
    assert "policy.named_buffers()" in source
    assert "update_hash_text(hasher, name)" in source
    assert "str(cpu_tensor.dtype)" in source
    assert "json.dumps(list(cpu_tensor.shape)" in source
    assert "tensor_raw_bytes(cpu_tensor)" in source


def test_preprocessed_batch_fingerprint_is_recursive_and_sorted():
    source = read_text("scripts/precision_place_eval_common.py")

    assert "def update_hash_nested" in source
    assert "for key in sorted(value.keys(), key=str):" in source
    assert "isinstance(value, torch.Tensor)" in source
    assert "update_hash_tensor(hasher, path=path, tensor=value)" in source
    assert "isinstance(value, (list, tuple))" in source
    assert "json.dumps(value, sort_keys=True" in source


def test_tensor_fingerprint_supports_bfloat16_raw_bytes():
    torch = pytest.importorskip("torch")
    from scripts import precision_place_eval_common as common

    tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)

    digest = common.nested_sha256(tensor)

    assert isinstance(digest, str)
    assert len(digest) == 64


def test_same_bfloat16_tensor_has_same_fingerprint():
    torch = pytest.importorskip("torch")
    from scripts import precision_place_eval_common as common

    left = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    right = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)

    assert common.nested_sha256(left) == common.nested_sha256(right)


def test_changed_bfloat16_value_changes_fingerprint():
    torch = pytest.importorskip("torch")
    from scripts import precision_place_eval_common as common

    original = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    changed = torch.tensor([1.0, 2.5, 3.0], dtype=torch.bfloat16)

    assert common.nested_sha256(original) != common.nested_sha256(changed)


def test_tensor_dtype_changes_fingerprint():
    torch = pytest.importorskip("torch")
    from scripts import precision_place_eval_common as common

    bfloat16_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)
    float16_tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16)

    assert common.nested_sha256(bfloat16_tensor) != common.nested_sha256(float16_tensor)


def test_tensor_shape_changes_fingerprint():
    torch = pytest.importorskip("torch")
    from scripts import precision_place_eval_common as common

    flat = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.bfloat16)
    matrix = flat.reshape(2, 2)

    assert common.nested_sha256(flat) != common.nested_sha256(matrix)


def test_formal_success_criterion_remains_frozen():
    protocol = yaml.safe_load(read_text("configs/evaluation/precision_place_v1.yaml"))
    task = yaml.safe_load(read_text("configs/task/precision_place.yaml"))["task"]

    assert protocol["formal_evaluation"]["success_definition"] == "contained_released_stable"
    assert task["success"]["metric"] == "contained_released_stable"
    assert task["success"]["stability"]["duration_s"] == 2.0
    assert task["success"]["release"]["required"] is True
    assert task["success"]["stability"]["required"] is True


def test_scripted_calibration_offset_is_not_applied_to_policy_actions():
    for relative_path in [
        "scripts/precision_place_eval_common.py",
        "scripts/evaluate_smolvla_precision_place_v1.py",
        "scripts/evaluate_pi05_precision_place_v1.py",
    ]:
        source = read_text(relative_path)
        assert "0.012" not in source
        assert "COMMAND_OFFSET" not in source

    common_source = read_text("scripts/precision_place_eval_common.py")
    assert 'controller_calibration_applied_to_policy": False' in common_source
    assert "applied_action = np.clip(raw_action" in common_source
