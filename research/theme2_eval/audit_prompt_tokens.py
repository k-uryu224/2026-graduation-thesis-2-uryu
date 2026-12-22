#!/usr/bin/env python3
"""Read-only tokenizer audit for Goal03 saved BASE/CONTROL/EXTRA prompts.

Loads only locally cached tokenizer assets and policy_preprocessor.json, never
policy weights or LIBERO. pi05 prompt state is a proxy, not the runtime state.
"""
import argparse
import hashlib
import json
from pathlib import Path

MODELS = {
    "smolvla": "HuggingFaceVLA/smolvla_libero",
    "pi05": "lerobot/pi05_libero_finetuned",
    "xvla": "lerobot/xvla-libero",
}
CONDITIONS = ("base", "control", "extra")
ORIGINAL = "open the top drawer and put the bowl inside"


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def iterate_strings(value, location=""):
    if isinstance(value, dict):
        for key, item in value.items():
            yield from iterate_strings(item, f"{location}.{key}" if location else str(key))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from iterate_strings(item, f"{location}[{i}]")
    elif isinstance(value, str):
        yield location, value


def extract_prompt(saved_result, condition):
    """Find exact instruction text in saved metadata; refuse ambiguous matches."""
    metadata = saved_result.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("metadata is missing or not a JSON object")
    observed_condition = metadata.get("condition")
    if observed_condition != condition:
        raise ValueError(f"Condition mismatch: {observed_condition!r} != {condition!r}")

    # Stored task string is the authoritative source. Do not reconstruct text.
    candidates = []
    for path, value in iterate_strings(metadata):
        text = value.strip()
        if not text.lower().startswith(ORIGINAL.lower()):
            continue
        if condition == "base" and "Additional information:" in text:
            continue
        if condition != "base" and "Additional information:" not in text:
            continue
        candidates.append((path, value))
    if not candidates:
        keys = ", ".join(sorted(metadata.keys()))
        raise ValueError(
            "Exact final prompt not found in saved result metadata. "
            f"metadata keys: {keys}. Do not guess; report this and stop."
        )
    values = set(x[1] for x in candidates)
    if len(values) != 1:
        raise ValueError("Multiple different final prompts found: " + ", ".join(p for p, _ in candidates))
    return candidates[0][1], candidates[0][0]


def find_cache_file(repo, filename):
    """Lookup only pre-existing local HF cache; no network, no writes."""
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(repo, filename)
    if isinstance(path, str) and Path(path).is_file():
        return Path(path)
    raise FileNotFoundError(
        f"Missing local cache: {repo}/{filename}. "
        "Do not automatically download; report the missing asset."
    )


def tokenizer_config(repo):
    path = find_cache_file(repo, "policy_preprocessor.json")
    config = json.loads(path.read_text(encoding="utf-8"))
    steps = [
        step["config"] for step in config.get("steps", [])
        if step.get("registry_name") == "tokenizer_processor"
    ]
    if len(steps) != 1:
        raise ValueError(f"Expected exactly one tokenizer step for {repo}, found {len(steps)}")
    step = steps[0]
    if not step.get("truncation", False):
        raise ValueError(f"Unexpected truncation config in {repo}: {step}")
    return path, step


def transformed_text(model, prompt):
    if model == "smolvla":
        # SmolVLA's preceding smolvla_new_line_processor adds a final newline.
        return prompt if prompt.endswith("\n") else prompt + "\n", "newline transform from SmolVLA"
    if model == "pi05":
        # PI05's preceding state-tokenizer step converts normalized robot state to
        # eight quantized bin IDs. This is a representative string ONLY. Because
        # actual normalized states were not saved in the prompt JSON, the exact
        # runtime prefix and resulting token IDs are NOT verified here.
        normalized_state_proxy = " ".join(["128"] * 8)
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        return (f"Task: {cleaned}, State: {normalized_state_proxy};\nAction: ",
                "pi05 representative state proxy; not the exact runtime input")
    if model == "xvla":
        return prompt, "direct task string"
    raise ValueError(model)


def inspect_tokenization(tokenizer, text, max_length, truncation_side):
    tokenizer.truncation_side = truncation_side
    full = tokenizer(text, add_special_tokens=True, truncation=False,
                     padding=False, return_offsets_mapping=True)
    limited = tokenizer(text, add_special_tokens=True, truncation=True,
                        max_length=max_length, padding=False,
                        return_offsets_mapping=True)
    full_ids = full["input_ids"]
    kept_ids = limited["input_ids"]
    offsets = limited.get("offset_mapping")
    last_char = max((e for s, e in offsets if e > s), default=None) if offsets else None
    return {
        "full_token_count": len(full_ids),
        "retained_token_count": len(kept_ids),
        "max_length": max_length,
        "truncated": len(full_ids) > max_length,
        "truncation_side": truncation_side,
        "retained_text_end_char": last_char,
        "original_text_chars": len(text),
        "tail_removed": None if last_char is None else len(text) - last_char,
        "visible_decoded": tokenizer.decode(kept_ids, skip_special_tokens=True),
        "missing_suffix": None if last_char is None else text[last_char:],
    }


def source_path(root, model, condition):
    if condition == "base":
        return root / "candidate_baseline/libero_goal_task03" / f"{model}_base.json"
    return root / "instruction_pilot/libero_goal_task03_v1" / f"{model}_{condition}.json"


def run(root, output):
    from transformers import AutoTokenizer

    report = {"schema_version": 1, "task": "libero_goal/3",
              "read_only": True,
              "limitations": [
                  "Tokenizer-only audit: no policy inference performed.",
                  "PI05 includes a representative discretized state prefix, not exact runtime state.",
                  "Full preprocessor token IDs are not proven identical for PI05.",
              ], "models": {}}
    for model, repo in MODELS.items():
        _, step = tokenizer_config(repo)
        tok_name = step["tokenizer_name"]
        # local_files_only prevents silent downloads of gated assets.
        tok = AutoTokenizer.from_pretrained(tok_name, local_files_only=True, use_fast=True)
        if not getattr(tok, "is_fast", False):
            raise RuntimeError(f"Fast tokenizer required for character offsets: {tok_name}")
        if step.get("padding_side"):
            tok.padding_side = step["padding_side"]
        maxlen = int(step["max_length"])
        model_data = {"checkpoint": repo, "tokenizer": tok_name, "max_length": maxlen,
                      "transform": None, "conditions": {}}
        for condition in CONDITIONS:
            path = source_path(root, model, condition)
            saved = json.loads(path.read_text(encoding="utf-8"))
            prompt, field = extract_prompt(saved, condition)
            text, explanation = transformed_text(model, prompt)
            outcome = inspect_tokenization(tok, text, maxlen, tok.truncation_side)
            model_data["transform"] = explanation
            model_data["conditions"][condition] = {
                "source_result": str(path), "metadata_field": field,
                "final_prompt": prompt, "prompt_sha256": sha256(prompt),
                "tokenizer_input": text, **outcome,
            }
            print(f"{model.upper():8s} {condition.upper():7s} "
                  f"tokens={outcome['full_token_count']}/{maxlen} "
                  f"truncated={outcome['truncated']} "
                  f"tail_chars={outcome['tail_removed']}", flush=True)
            if outcome["truncated"]:
                print("  DECODED_TAIL:", outcome["visible_decoded"][-110:].replace("\n", "\\n"), flush=True)
                print("  OMITTED_TEXT:", repr(outcome["missing_suffix"]), flush=True)
        report["models"][model] = model_data
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print("STEP23_TOKENIZER_AUDIT_COMPLETE")
    print("REPORT:", output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("results/theme2_eval"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Output already exists; will not overwrite")
    run(args.root, args.output)


if __name__ == "__main__":
    main()
