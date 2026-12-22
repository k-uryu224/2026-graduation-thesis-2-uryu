"""CPU-only test of the read-only source audit (no LeRobot imports)."""
from pathlib import Path
from tempfile import TemporaryDirectory

from audit_prompt_rng_sources import audit, read_hits, print_summary


def test():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        atlas = root / "atlas"
        project = root / "project"
        pkg = root / "lerobot"
        (atlas / "experiments").mkdir(parents=True)
        (project / "research/theme2_eval").mkdir(parents=True)
        for name in ("smolvla", "pi05", "xvla"):
            (pkg / "policies" / name).mkdir(parents=True)
            (pkg / "policies" / name / "model.py").write_text(
                "def select_action(obs):\n    noise = torch.randn_like(obs)\n    return noise\n",
                encoding="utf-8",
            )
        (atlas / "experiments/model_adapters.py").write_text(
            "env.reset(seed=42)\ntorch.manual_seed(42)\n",
            encoding="utf-8",
        )
        (project / "research/theme2_eval/run_goal03_prompt_pilot.py").write_text(
            'tokenizer(text, truncation=True, max_length=128)\n', encoding="utf-8"
        )
        hits = read_hits(pkg / "policies/xvla/model.py")
        assert any("randn" in v["source"] for v in hits["stochastic_action"])
        print("STOCHASTIC_SOURCE_DETECTION_OK")
        report = audit(atlas, project, pkg)
        assert len([f for f in report["files"] if f["group"].startswith("policy_")]) == 3
        assert any("manual_seed" in hit["source"] for file in report["files"]
                   for hit in file["matches"]["seed_reset"])
        assert any("truncation" in hit["source"] for file in report["files"]
                   for hit in file["matches"]["text_processing"])
        print("SEED_AND_TOKENIZER_SOURCE_DETECTION_OK")
        print("STEP22_UNIT_TEST_OK")


if __name__ == "__main__":
    test()
