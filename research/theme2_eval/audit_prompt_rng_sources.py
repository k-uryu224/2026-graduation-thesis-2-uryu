"""Read-only source audit for VLA prompt preprocessing and stochastic inference.

Does not load VLA checkpoints, initialize CUDA, or create LIBERO environments.
Reports source-line evidence, not proof of which runtime branch executes.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

MODELS = ("smolvla", "pi05", "xvla")
PATTERNS = {
    "seed_reset": re.compile(
        r"manual_seed|seed_everything|set_seed|random\.seed|numpy\.random\.seed|"
        r"np\.random\.seed|default_rng|\bseed\b|\.reset\(", re.I
    ),
    "stochastic_action": re.compile(
        r"randn|rand_like|torch\.rand\b|random\.|\bnoise\b|sample_actions?|"
        r"select_action|temperature|multinomial|num_inference_steps|"
        r"num_steps|action_chunk|generator", re.I
    ),
    "text_processing": re.compile(
        r"tokenizer|tokeniz|truncat|max_length|max_token|max_seq|"
        r"input_ids|attention_mask|padding|\btask\b|text_processor|"
        r"processor", re.I
    ),
}


def read_hits(path: Path) -> dict:
    """Return all matching lines, with exact source line numbers."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return {
        section: [
            {"line": i, "source": line.strip()[:350]}
            for i, line in enumerate(lines, 1) if regex.search(line)
        ]
        for section, regex in PATTERNS.items()
    }


def lerobot_root() -> Path | None:
    # Locate the installed Python package without importing its heavy submodules.
    spec = importlib.util.find_spec("lerobot")
    if spec and spec.submodule_search_locations:
        for loc in spec.submodule_search_locations:
            root = Path(loc).resolve()
            if root.is_dir():
                return root
    for site in (Path(sys.prefix) / "lib").glob("python*/site-packages/lerobot"):
        if site.is_dir():
            return site.resolve()
    return None


def collect_files(atlas: Path, project: Path, pkg: Path | None) -> tuple[list[tuple[str, Path]], list[str]]:
    targets = [
        ("atlas_adapter", atlas / "experiments/model_adapters.py"),
        ("baseline_runner", project / "research/theme2_eval/run_candidate_baseline.py"),
        ("prompt_runner", project / "research/theme2_eval/run_goal03_prompt_pilot.py"),
        ("instruction_runner", project / "research/theme2_eval/run_instruction_probe.py"),
    ]
    missing = []
    if pkg is None:
        missing.append("LeRobot package root could not be located")
    else:
        for model in MODELS:
            d = pkg / "policies" / model
            if not d.is_dir():
                missing.append(f"Policy directory missing: {d}")
                continue
            for path in sorted(d.rglob("*.py")):
                if "__pycache__" not in path.parts:
                    targets.append((f"policy_{model}", path))
        for subdir in ("processor", "envs"):
            d = pkg / subdir
            if d.is_dir():
                for path in sorted(d.glob("*.py")):
                    # Keep common helper coverage narrow to avoid huge reports.
                    if subdir == "envs" and path.name not in ("libero.py", "factory.py", "configs.py"):
                        continue
                    targets.append((f"common_{subdir}", path))
    found = []
    for label, path in targets:
        if path.is_file():
            found.append((label, path))
        else:
            missing.append(str(path))
    return found, missing


def audit(atlas: Path, project: Path, pkg: Path | None) -> dict:
    files, missing = collect_files(atlas, project, pkg)
    return {
        "purpose": "read_only_source_inspection_not_runtime_proof",
        "atlas_root": str(atlas),
        "project_root": str(project),
        "lerobot_root": str(pkg) if pkg else None,
        "missing_paths": missing,
        "files": [
            {"group": group, "path": str(path), "matches": read_hits(path)}
            for group, path in files
        ],
    }


def print_summary(report: dict, max_lines: int = 14) -> None:
    print("AUDIT_MODE: READ_ONLY_NO_MODEL_LOAD")
    print("ATLAS_ROOT:", report["atlas_root"])
    print("LEROBOT_ROOT:", report["lerobot_root"])
    print("FILE_COUNT:", len(report["files"]))
    for missing in report["missing_paths"]:
        print("MISSING:", missing)
    # Report the most informative first matches for each model/category.
    for group in ("atlas_adapter", "baseline_runner", "prompt_runner", "instruction_runner",
                  "policy_smolvla", "policy_pi05", "policy_xvla", "common_processor"):
        entries = [f for f in report["files"] if f["group"] == group]
        if not entries:
            continue
        print(f"\n=== {group} ===")
        for category in PATTERNS:
            matches = [
                (entry["path"], hit) for entry in entries for hit in entry["matches"][category]
            ]
            print(f"{category}: {len(matches)} matching source lines")
            for path, hit in matches[:max_lines]:
                print(f"  {path}:{hit['line']} | {hit['source']}")
            if len(matches) > max_lines:
                print(f"  ... {len(matches)-max_lines} more in saved JSON")
    print("\nLIMITATION: grep-like source matches do not prove runtime use, actual token survival, or determinism.")
    print("STEP22_SOURCE_AUDIT_COMPLETE")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-root", type=Path,
                        default=Path.home() / "vla-instruction-transfer-deps/action-atlas")
    parser.add_argument("--project-root", type=Path,
                        default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    atlas = args.atlas_root.expanduser().resolve()
    project = args.project_root.expanduser().resolve()
    pkg = lerobot_root()
    if not (atlas / "experiments/model_adapters.py").is_file():
        raise FileNotFoundError("Missing Action Atlas adapter source")
    if args.output.exists():
        raise FileExistsError(f"Refusing overwrite: {args.output}")
    report = audit(atlas, project, pkg)
    output = args.output.expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print("REPORT_JSON:", output)
    print_summary(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
