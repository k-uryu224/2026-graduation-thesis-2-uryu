"""Offline tests for read-only AST audit; temporary synthetic files only."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "tools" / "audit_adapter_hooks.py"
spec = importlib.util.spec_from_file_location("audit_adapter_hooks", SCRIPT)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class AuditTests(unittest.TestCase):
    def roots(self, temp):
        base = Path(temp)
        repo = base / "repo"
        atlas = base / "atlas"
        (repo / "experiments").mkdir(parents=True)
        (atlas / "lerobot/src/lerobot/envs").mkdir(parents=True)
        (repo / "experiments/model_adapters.py").write_text(
            "class SmolVLAAdapter:\n"
            "    def run_episode(self, env):\n"
            "        action = self.policy.select_action(env.reset())\n"
            "        env.step(action)\n"
        )
        (atlas / "lerobot/src/lerobot/envs/libero.py").write_text(
            "class LiberoEnv:\n"
            "    def reset(self): pass\n"
            "    def step(self, action): return action\n"
        )
        return repo, atlas

    def test_ast_extraction_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo, atlas = self.roots(tmp)
            spec0 = {"path":"experiments/model_adapters.py","symbols":{
                "function":set(),"class":{"SmolVLAAdapter":{"run_episode"}}}}
            out = audit.inspect_file(repo,spec0)
            self.assertTrue(out["syntax_ok"])
            self.assertEqual(out["sha256"],hashlib.sha256(
                (repo/"experiments/model_adapters.py").read_bytes()).hexdigest())
            method=out["targets"][0]
            self.assertEqual(method["owner"],"SmolVLAAdapter")
            self.assertIn("self.policy.select_action",method["calls_of_interest"])
            self.assertIn("env.step",method["calls_of_interest"])
            self.assertIn("env.reset",method["calls_of_interest"])

    def test_report_marks_missing_without_guessing(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo,atlas=self.roots(tmp)
            report=audit.build_report(repo,atlas)
            self.assertEqual(report["audit_mode"],"read_only_ast_no_project_import")
            self.assertFalse(report["project_execution"])
            self.assertTrue(report["missing_sources"])
            self.assertEqual(len(report["files"]),7)

    def test_dry_run_logic_has_no_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo,atlas=self.roots(tmp)
            output=Path(tmp)/"new/report.json"
            report=audit.build_report(repo,atlas)
            self.assertFalse(output.exists())
            self.assertTrue(report["files"]["action_atlas_adapters"]["exists"])

    def test_write_once_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/"report.json"
            target.write_text("keep")
            with self.assertRaises(FileExistsError):
                audit.write_report({"ok":True},target)
            self.assertEqual(target.read_text(),"keep")

    def test_invalid_python_reported_not_executed(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo,atlas=self.roots(tmp)
            p=repo/"experiments/model_adapters.py"
            p.write_text("def broken(:\n")
            out=audit.inspect_file(repo,{"path":"experiments/model_adapters.py",
                "symbols":{"function":set(),"class":{}}})
            self.assertFalse(out["syntax_ok"])
            self.assertIn("SyntaxError",out["error"])


if __name__=="__main__":
    unittest.main()
