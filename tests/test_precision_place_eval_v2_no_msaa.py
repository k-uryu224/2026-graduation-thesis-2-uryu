from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml


ROOT = Path(__file__).resolve().parents[1]
COMMON_PATH = ROOT / "scripts/precision_place_eval_common.py"

spec = importlib.util.spec_from_file_location(
    "precision_place_eval_common_v2_test",
    COMMON_PATH,
)
assert spec is not None
assert spec.loader is not None

common = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = common
spec.loader.exec_module(common)


def load_yaml(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_v2_protocol_is_frozen_no_msaa():
    path = ROOT / "configs/evaluation/precision_place_v2_no_msaa.yaml"
    protocol = common.load_protocol(path)

    assert protocol["id"] == "precision_place_eval_v2_no_msaa"
    assert protocol["frozen"] is True
    assert protocol["render"]["offsamples"] == 0
    assert (
        protocol["controller_calibration"]["apply_scripted_command_offset_to_policy"]
        is False
    )


def test_v2_changes_only_render_and_checkpoint_identity():
    v1 = load_yaml(ROOT / "configs/evaluation/precision_place_v1.yaml")
    v2 = load_yaml(ROOT / "configs/evaluation/precision_place_v2_no_msaa.yaml")

    assert v1["task"] == v2["task"]
    assert v1["scene"] == v2["scene"]
    assert v1["dataset"] == v2["dataset"]
    assert v1["positions"] == v2["positions"]
    assert v1["variations"] == v2["variations"]
    assert v1["policy_noise_seeds"] == v2["policy_noise_seeds"]
    assert v1["rollout"] == v2["rollout"]
    assert v1["formal_evaluation"] == v2["formal_evaluation"]
    assert v1["controller_calibration"] == v2["controller_calibration"]

    assert v2["render"] == {"offsamples": 0}
    assert "v2_no_msaa" in v2["models"]["smolvla"]["checkpoint"]
    assert "v2_no_msaa" in v2["models"]["pi05"]["checkpoint"]


def test_apply_render_config_preserves_v1_default():
    model = SimpleNamespace(
        vis=SimpleNamespace(
            quality=SimpleNamespace(offsamples=4),
        ),
    )

    effective = common.apply_render_config(model, {})

    assert effective == 4
    assert model.vis.quality.offsamples == 4


def test_apply_render_config_sets_v2_no_msaa():
    model = SimpleNamespace(
        vis=SimpleNamespace(
            quality=SimpleNamespace(offsamples=4),
        ),
    )

    effective = common.apply_render_config(
        model,
        {"render": {"offsamples": 0}},
    )

    assert effective == 0
    assert model.vis.quality.offsamples == 0
