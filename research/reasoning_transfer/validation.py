"""Standard-library validation for the shipped JSON Schema subset and cross-record invariants.

No simulator, VLA, GPU, file writer or evaluation algorithm is invoked.
"""
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath

SCHEMAS = Path(__file__).parent / "schemas"
KINDS = ("trial", "policy_call", "step", "outcome", "assessment")


class ValidationError(ValueError):
    """Invalid or internally inconsistent research record."""


def require(condition, message):
    if not condition:
        raise ValidationError(message)


def _json_type(value, kind):
    if kind == "number":
        return type(value) in (int, float) and (type(value) is int or math.isfinite(value))
    return type(value) is {"object": dict, "array": list, "string": str,
                           "integer": int, "boolean": bool, "null": type(None)}[kind]


def _check(value, schema, path="$"):
    # Implements only keywords used by the five bundled schemas.
    allowed = {"$schema", "title", "type", "properties", "required",
               "additionalProperties", "items", "minItems", "maxItems",
               "minLength", "minimum", "maximum", "pattern", "enum", "anyOf"}
    require(not (set(schema) - allowed), f"{path}: unsupported schema keyword")
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                _check(value, option, path)
                break
            except ValidationError:
                continue
        else:
            raise ValidationError(f"{path}: no allowed type/variant")
        return
    if "enum" in schema:
        require(any(type(value) is type(x) and value == x for x in schema["enum"]),
                f"{path}: invalid enum value {value!r}")
    if "type" in schema:
        require(_json_type(value, schema["type"]), f"{path}: expected {schema['type']}")
    if type(value) is dict:
        props = schema.get("properties", {})
        require(not (set(schema.get("required", [])) - value.keys()), f"{path}: missing fields")
        if schema.get("additionalProperties") is False:
            require(not (value.keys() - props.keys()), f"{path}: unexpected fields")
        for key in props.keys() & value.keys():
            _check(value[key], props[key], f"{path}.{key}")
    if type(value) is list:
        require(len(value) >= schema.get("minItems", 0), f"{path}: too few elements")
        require(len(value) <= schema.get("maxItems", len(value)), f"{path}: too many elements")
        for i, item in enumerate(value):
            _check(item, schema["items"], f"{path}[{i}]")
    if type(value) is str:
        require(len(value) >= schema.get("minLength", 0), f"{path}: empty string")
        if "pattern" in schema:
            require(re.fullmatch(schema["pattern"], value) is not None, f"{path}: invalid format")
    if type(value) in (int, float):
        require(value >= schema.get("minimum", value), f"{path}: below minimum")
        require(value <= schema.get("maximum", value), f"{path}: above maximum")


def _artifact_paths(value):
    if type(value) is dict:
        if set(value) == {"path", "sha256"}:
            path = value["path"]
            p = PurePosixPath(path)
            require(not p.is_absolute() and ".." not in p.parts and
                    str(p) == path and path != "." and "\\" not in path and "\x00" not in path
                    and ":" not in path, f"Invalid relative artifact path: {path!r}")
        for item in value.values():
            _artifact_paths(item)
    elif type(value) is list:
        for item in value:
            _artifact_paths(item)


def _unique(values, message):
    require(len(values) == len(set(values)), message)


def validate(kind, record):
    """Validate one record. Return None on success; raise ValidationError otherwise."""
    require(kind in KINDS, "Unknown record kind")
    schema = json.loads((SCHEMAS / (kind + ".schema.json")).read_text(encoding="utf-8"))
    _check(record, schema)
    _artifact_paths(record)
    if kind == "trial":
        digest = hashlib.sha256(record["supplied_instruction"].encode("utf-8")).hexdigest()
        require(digest == record["supplied_instruction_sha256"], "Instruction digest mismatch")
        _unique([x["info_id"] for x in record["information"]], "Duplicate information ID")
        for info in record["information"]:
            labels = info["labels"]
            _unique(labels, "Duplicate labels")
            require(not ({"OUT", "HOLD"} & set(labels)) or len(labels) == 1,
                    "OUT/HOLD must be exclusive per proposition")
            if info["truth"] != "unknown":
                require(bool(info["truth_evidence"]), "Verified truth requires evidence")
            # Origin is never inferred from content labels.
            if info["origin"] == "external_reasoning":
                require(bool(info["source_ref"]), "External reasoning origin requires source reference")
    elif kind == "policy_call":
        ids, mask = record["input_ids"], record["attention_mask"]
        actual = record["capture_status"] == "actual"
        if actual:
            require(ids is not None, "Actual input capture requires token IDs")
            if mask is not None:
                require(len(ids) == len(mask), "Token/mask length mismatch")
            if record["token_limit"] is not None:
                require(len(ids) <= record["token_limit"], "Actual token length exceeds limit")
        else:
            require(ids is None and mask is None, "Unavailable capture must not contain tokens")
        _unique([x["info_id"] for x in record["information_retention"]], "Duplicate retention ID")
        if record["original_instruction_retention"] != "unknown":
            require(actual and bool(record["original_instruction_evidence"]),
                    "Instruction retention claim requires actual capture and evidence")
        for item in record["information_retention"]:
            if item["status"] != "unknown":
                require(actual and bool(item["evidence"]), "Information retention requires actual capture and evidence")
    elif kind == "step":
        n = record["step"]
        require(record["state_before"]["state_index"] == n - 1 and
                record["state_after"]["state_index"] == n, "State/step index mismatch")
        require(all(x["state_index"] == n-1 for x in record["observation_refs"]),
                "Observation must refer to pre-action state")
        _unique([x["view_id"] for x in record["observation_refs"]], "Duplicate observation view")
    elif kind == "outcome":
        status, stop = record["status"], record["stop_reason"]
        require((status == "completed" and stop in ("terminated", "truncated", "max_steps"))
                or (status == stop and status in ("error", "aborted")), "Outcome status/stop mismatch")
        if status != "completed":
            require(record["environment_success"] is None, "Incomplete run cannot report final success")
        if status == "error":
            require(bool(record["error_message"]), "Error outcome requires message")
        else:
            require(record["error_message"] is None, "Unexpected error message")
        if status == "completed" and stop == "terminated":
            require(record["terminal_state_before_reset"] is True,
                    "Terminated outcome requires verified pre-reset state")
    elif kind == "assessment":
        _unique(record["info_ids"], "Duplicate assessment info IDs")
        _unique(record["comparison_run_ids"], "Duplicate comparison IDs")
        require(record["run_id"] not in record["comparison_run_ids"], "Self comparison")
        for key in ("input_retention","behavior_response","semantic_alignment",
                    "execution_achievement","mechanism","basic_operation"):
            item = record[key]
            if item["status"] in ("pass","fail"):
                require(bool(item["evidence"]) and bool(item["rationale"]),
                        f"{key}: assessed claim requires evidence and rationale")
        if record["semantic_alignment"]["status"] == "pass":
            require(record["input_retention"]["status"] == "pass" and
                    record["behavior_response"]["status"] == "pass" and
                    bool(record["comparison_run_ids"]),
                    "Semantic alignment requires retention, response and comparison evidence")


def validate_episode(trial, calls, steps, outcome):
    """Cross-check ordered records of one run, without judging information use."""
    validate("trial", trial)
    validate("outcome", outcome)
    for call in calls:
        validate("policy_call", call)
    for step in steps:
        validate("step", step)
    run = trial["run_id"]
    require(all(r["run_id"] == run for r in [*calls,*steps,outcome]), "Run ID mismatch")
    require(len(steps) == outcome["steps"] <= trial["max_steps"], "Step count/horizon mismatch")
    require([s["step"] for s in steps] == list(range(1,len(steps)+1)), "Non-contiguous steps")
    if outcome["status"] == "completed":
        require(bool(steps), "Completed run must have steps")
    ids = {x["info_id"] for x in trial["information"]}
    callmap = {c["policy_call_id"]: c for c in calls}
    require(len(callmap) == len(calls), "Duplicate policy call IDs")
    for c in calls:
        require({x["info_id"] for x in c["information_retention"]} == ids,
                "Policy call retention IDs do not match trial information")
        require(c["step"] <= len(steps) + (outcome["status"] != "completed"),
                "Policy call step outside run")
    previous = trial["initial_state"]
    used = set()
    for i,s in enumerate(steps):
        call_id = s["policy_call_id"]
        require(call_id in callmap, "Missing policy call")
        call = callmap[call_id]
        require(call["step"] <= s["step"], "Policy call occurs after action")
        if call_id not in used:
            require(call["step"] == s["step"], "First action does not match policy call step")
        used.add(call_id)
        for field in ("qpos","qvel"):
            require(s["state_before"][field] == previous[field], "State continuity mismatch")
            require(len(s["state_after"][field]) == len(previous[field]), "State dimension changed")
        previous = s["state_after"]
        if i < len(steps)-1:
            require(not (s["terminated"] or s["truncated"]), "Action after terminal step")
    if outcome["status"] == "completed":
        require(used == set(callmap), "Unused policy call in completed run")
        last = steps[-1]
        expected = ("terminated" if last["terminated"] else
                    "truncated" if last["truncated"] else "max_steps")
        require(outcome["stop_reason"] == expected, "Stop reason contradicts last step")
        if expected == "max_steps":
            require(len(steps) == trial["max_steps"], "Premature max_steps outcome")
        require(outcome["environment_success"] is last["environment_success"], "Success mismatch")
    return None
