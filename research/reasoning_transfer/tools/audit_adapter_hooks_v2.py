"""Read-only AST audit of Action Atlas/LeRobot integration hooks; never imports project code."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any

TARGETS = {
    "action_atlas_adapters": {
        "root": "action_atlas",
        "path": "experiments/model_adapters.py",
        "symbols": {
            "function": {"get_adapter", "_lerobot_prepare_batch"},
            "class": {
                "SmolVLAAdapter": {"create_env", "load_model", "prepare_batch", "run_episode"},
                "Pi05Adapter": {"create_env", "load_model", "prepare_batch", "run_episode"},
                "XVLAAdapter": {"create_env", "load_model", "prepare_batch", "run_episode"},
            },
        },
    },
    "libero_environment": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/envs/libero.py",
        "symbols": {"class": {"LiberoEnv": {"__init__", "reset", "step", "_format_raw_obs"}}},
    },
    "environment_factory": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/envs/factory.py",
        "symbols": {"function": {"make_env", "make_env_pre_post_processors"}},
    },
    "smolvla_policy": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/policies/smolvla/modeling_smolvla.py",
        "symbols": {"class": {"SmolVLAPolicy": {"select_action", "_get_action_chunk", "predict_action_chunk", "sample_actions"}}},
    },
    "pi05_policy": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/policies/pi05/modeling_pi05.py",
        "symbols": {"class": {"PI05Policy": {"select_action", "predict_action_chunk", "sample_actions"}}},
    },
    "xvla_policy": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/policies/xvla/modeling_xvla.py",
        "symbols": {"class": {"XVLAPolicy": {"select_action", "_get_action_chunk", "generate_actions"}}},
    },
    "xvla_action_transform": {
        "root": "action_atlas",
        "path": "lerobot/src/lerobot/policies/xvla/processor_xvla.py",
        "symbols": {"function": {"make_xvla_libero_pre_post_processors"}},
    },
}


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _call_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Call):
        return _call_name(node.func)
    return ""


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = [a.arg for a in node.args.posonlyargs + node.args.args]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    return f"{node.name}({', '.join(args)})"


def _method_record(node: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> dict[str, Any]:
    calls = sorted({_call_name(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)} - {""})
    return {
        "name": node.name,
        "signature": _signature(node),
        "line_start": node.lineno,
        "line_end": getattr(node, "end_lineno", node.lineno),
        "calls_of_interest": [c for c in calls if any(
            token in c.lower() for token in (
                "select_action", "preprocess", "postprocess", "token", "encode",
                "reset", "step", "observe", "observation", "action", "render",
                "check_success", "format_raw_obs", "processor"
            )
        )],
        "source_excerpt": ast.get_source_segment(source, node),
    }


def inspect_file(root: Path, spec: dict[str, Any]) -> dict[str, Any]:
    path = root / spec["path"]
    record: dict[str, Any] = {
        "relative_path": spec["path"],
        "exists": path.is_file(),
        "sha256": None,
        "syntax_ok": None,
        "targets": [],
        "error": None,
    }
    if not path.is_file():
        record["error"] = "missing"
        return record
    raw = path.read_bytes()
    record["sha256"] = hashlib.sha256(raw).hexdigest()
    try:
        source = raw.decode("utf-8")
        tree = ast.parse(source, filename=str(path))
    except (UnicodeDecodeError, SyntaxError) as exc:
        record["syntax_ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}"
        return record
    record["syntax_ok"] = True
    want = spec["symbols"]
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in want.get("function", set()):
                record["targets"].append({"owner": None, **_method_record(node, source)})
        elif isinstance(node, ast.ClassDef) and node.name in want.get("class", {}):
            wanted_methods = want["class"][node.name]
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) and member.name in wanted_methods:
                    record["targets"].append({"owner": node.name, **_method_record(member, source)})
    record["target_count"] = len(record["targets"])
    return record


def build_report(repo_root: Path, action_atlas_root: Path) -> dict[str, Any]:
    sources = {}
    missing = []
    for name, spec in TARGETS.items():
        root = repo_root if spec["root"] == "repo" else action_atlas_root
        item = inspect_file(root, spec)
        sources[name] = item
        if not item["exists"]:
            missing.append(name)
    return {
        "schema_version": "1.0",
        "stage": "step34_3a_static_adapter_hook_audit_v2",
        "audit_mode": "read_only_ast_no_project_import",
        "audit_script_version": "2",
        "repo_root": str(repo_root.resolve()),
        "action_atlas_root": str(action_atlas_root.resolve()),
        "project_execution": False,
        "model_loaded": False,
        "environment_created": False,
        "files": sources,
        "missing_sources": missing,
        "limitations": [
            "AST call sites do not prove runtime execution, token survival, actual tensor contents, or behavior.",
            "A missing source may indicate a different repository layout; report it rather than guessing.",
            "The audit does not modify source files or run an evaluation.",
        ],
    }


def write_report(report: dict[str, Any], output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # Exclusive create prevents replacement if another process wins after the pre-check.
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
        stream.flush()


def main() -> int:
    parser = argparse.ArgumentParser(description="Static source audit only; does not import or execute models.")
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--action-atlas-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.repo_root.is_dir() or not args.action_atlas_root.is_dir():
        parser.error("Both source roots must already exist")
    report = build_report(args.repo_root, args.action_atlas_root)
    print("STEP34_3A_AUDIT_FILES:", len(report["files"]))
    print("STEP34_3A_MISSING_SOURCES:", len(report["missing_sources"]))
    for key, item in report["files"].items():
        print(f"{key}: exists={item['exists']} target_count={item.get('target_count', 0)}")
    if args.dry_run:
        print("STEP34_3A_DRY_RUN_OK")
        return 0
    write_report(report, args.output)
    print("STEP34_3A_AUDIT_SAVED:", args.output)
    print("STEP34_3A_AUDIT_COMPLETE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
