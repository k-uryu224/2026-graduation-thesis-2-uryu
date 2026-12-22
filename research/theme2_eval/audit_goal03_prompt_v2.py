#!/usr/bin/env python3
"""Audit short Goal03 CONTROL/EXTRA text with each model's local tokenizer.

Read-only with respect to existing files; writes one NEW versioned JSON report.
No VLA policy loading, CUDA inference, LIBERO env, network, or Git operations.
pi05 uses the same representative quantized-state proxy as Step23, not the
exact runtime preprocessor input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from audit_prompt_tokens import (
    MODELS,
    extract_prompt,
    find_cache_file,
    inspect_tokenization,
    tokenizer_config,
    transformed_text,
)
from run_instruction_probe import compose_task_description

CONDITIONS = ("base", "control", "extra")
ORIGINAL = "open the top drawer and put the bowl inside"


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_v2_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config.get("schema_version"), config.get("suite"), config.get("task_id")) != (2, "libero_goal", 3):
        raise ValueError("Expected Goal03 version-2 prompt config")
    conditions = config.get("conditions", {})
    if set(conditions) != {"control", "extra"}:
        raise ValueError("Config must have control and extra only")
    for name in ("control", "extra"):
        text = conditions[name].get("text")
        if not isinstance(text, str) or not text or text != text.strip():
            raise ValueError(f"Invalid additional text: {name}")
        if "Additional information:" in text or ORIGINAL in text:
            raise ValueError(f"Condition text must not contain header or full task: {name}")
    return config


def base_prompts(root: Path) -> dict:
    """Use unchanged model-specific BASE metadata as authoritative source."""
    result = {}
    for model in MODELS:
        path = root / "candidate_baseline" / "libero_goal_task03" / f"{model}_base.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        metadata = data.get("metadata") or {}
        if (metadata.get("model"), metadata.get("suite"), metadata.get("task_id"),
            metadata.get("max_steps")) != (model, "libero_goal", 3, 280):
            raise ValueError(f"BASE metadata mismatch for {model}")
        prompt, field = extract_prompt(data, "base")
        if prompt != ORIGINAL:
            raise ValueError(f"Unexpected BASE text for {model}: {prompt!r}")
        result[model] = {"base": prompt, "path": str(path), "field": field}
    return result


def make_condition_prompts(base: str, config: dict) -> dict:
    """Use the EXACT existing text-composition function from the Step8 runner."""
    if base != ORIGINAL:
        raise ValueError("BASE task string differs from expected benchmark instruction")
    return {
        "base": compose_task_description(base, "base"),
        "control": compose_task_description(base, "extra", config["conditions"]["control"]["text"]),
        "extra": compose_task_description(base, "extra", config["conditions"]["extra"]["text"]),
    }


def check_result(model: str, condition: str, prompt: str, transformed: str, result: dict,
                 additional: str | None) -> None:
    """Fail closed when any requested information may be missing."""
    if ORIGINAL not in transformed:
        raise ValueError(f"Transformed input lost original task: {model}/{condition}")
    if additional is not None and additional not in transformed:
        raise ValueError(f"Transformed input lost added information: {model}/{condition}")
    if result["truncated"] or result["full_token_count"] > result["max_length"]:
        raise ValueError(
            f"Tokenizer truncation: {model}/{condition} "
            f"{result['full_token_count']}/{result['max_length']}"
        )
    if result["retained_token_count"] != result["full_token_count"]:
        raise ValueError(f"Retained token mismatch: {model}/{condition}")


def audit(root: Path, config_path: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    from transformers import AutoTokenizer

    config = load_v2_config(config_path)
    reference = base_prompts(root)
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    report = {
        "schema_version": 1,
        "experiment_version": config["version_label"],
        "purpose": "Tokenizer survival preflight; NOT a task-performance result",
        "config_path": str(config_path),
        "config_sha256": config_sha,
        "status": "all_conditions_fit_or_stop",
        "limitations": [
            "Tokenizer-only validation, not policy execution.",
            "PI05 includes representative quantized-state proxy, not exact runtime input.",
            "This does not establish that the model semantically uses the information.",
            "Text-level presence is not equivalent to attention or behavioral compliance.",
        ],
        "models": {},
    }
    for model, repo in MODELS.items():
        _, step = tokenizer_config(repo)
        tok_name = step["tokenizer_name"]
        tokenizer = AutoTokenizer.from_pretrained(tok_name, local_files_only=True, use_fast=True)
        if not getattr(tokenizer, "is_fast", False):
            raise RuntimeError(f"Fast tokenizer needed for offset verification: {tok_name}")
        if step.get("padding_side"):
            tokenizer.padding_side = step["padding_side"]
        maxlen = int(step["max_length"])
        if model == "smolvla" and maxlen != 48:
            raise ValueError(f"Unexpected SmolVLA tokenizer limit {maxlen}")
        if model == "pi05" and maxlen != 200:
            raise ValueError(f"Unexpected pi05 tokenizer limit {maxlen}")
        if model == "xvla" and maxlen != 50:
            raise ValueError(f"Unexpected X-VLA tokenizer limit {maxlen}")
        model_prompts = make_condition_prompts(reference[model]["base"], config)
        per_condition = {}
        for condition, prompt in model_prompts.items():
            transformed, note = transformed_text(model, prompt)
            stats = inspect_tokenization(tokenizer, transformed, maxlen, tokenizer.truncation_side)
            additional = None if condition == "base" else config["conditions"][condition]["text"]
            print(f"{model.upper():8s} {condition.upper():7s} "
                  f"TOKENS={stats['full_token_count']}/{maxlen} "
                  f"TRUNCATED={stats['truncated']}", flush=True)
            check_result(model, condition, prompt, transformed, stats, additional)
            per_condition[condition] = {
                "final_prompt": prompt,
                "final_prompt_sha256": digest(prompt),
                "additional_information": additional,
                "model_input_transform": note,
                "tokenizer_input": transformed,
                "base_text_present_before_tokenization": True,
                "additional_text_present_before_tokenization": True,
                **stats,
            }
        report["models"][model] = {
            "checkpoint": repo,
            "base_source": reference[model],
            "tokenizer": tok_name,
            "max_length": maxlen,
            "truncation_side": tokenizer.truncation_side,
            "conditions": per_condition,
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print("STEP24_ALL_MODEL_PROMPTS_FIT")
    print("STEP24_TOKEN_AUDIT_COMPLETE")
    print("OUTPUT:", output)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/theme2_eval"))
    parser.add_argument("--config", type=Path,
                        default=Path(__file__).with_name("goal03_conditions_v2.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit(args.root, args.config, args.output)


if __name__ == "__main__":
    main()
