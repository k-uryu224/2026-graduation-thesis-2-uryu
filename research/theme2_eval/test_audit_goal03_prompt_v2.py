"""GPU-free and network-free unit checks for Step24 prompt candidate design."""
from pathlib import Path
import tempfile
import json

from audit_goal03_prompt_v2 import (
    ORIGINAL,
    check_result,
    load_v2_config,
    make_condition_prompts,
)

config = load_v2_config(Path(__file__).with_name("goal03_conditions_v2.json"))
prompts = make_condition_prompts(ORIGINAL, config)
assert prompts["base"] == ORIGINAL
assert all(x.startswith(ORIGINAL + "\n\nAdditional information:\n")
           for name, x in prompts.items() if name != "base")
assert prompts["control"] != prompts["extra"]
for name in ("control", "extra"):
    assert config["conditions"][name]["text"] in prompts[name]
    assert len(config["conditions"][name]["text"].split()) < 25
print("FROZEN_SHORT_PROMPT_COMPOSITION_OK")

with tempfile.TemporaryDirectory() as folder:
    testconfig = Path(folder) / "bad.json"
    bad = json.loads(json.dumps(config))
    bad["schema_version"] = 1
    testconfig.write_text(json.dumps(bad), encoding="utf-8")
    try:
        load_v2_config(testconfig)
        raise AssertionError("Version guard did not reject old version")
    except ValueError:
        pass
print("CONDITION_VERSION_GUARD_OK")

mock_result = {"truncated": False, "full_token_count": 30,
               "retained_token_count": 30, "max_length": 48}
check_result("smolvla", "extra", prompts["extra"], prompts["extra"], mock_result,
             config["conditions"]["extra"]["text"])
for invalid in (
    {"truncated": True, "full_token_count": 60, "retained_token_count": 48, "max_length": 48},
    {"truncated": False, "full_token_count": 30, "retained_token_count": 29, "max_length": 48},
):
    try:
        check_result("smolvla", "extra", prompts["extra"], prompts["extra"], invalid,
                     config["conditions"]["extra"]["text"])
        raise AssertionError("Should reject truncated/mismatched token count")
    except ValueError:
        pass
try:
    check_result("smolvla", "extra", prompts["extra"], ORIGINAL, mock_result,
                 config["conditions"]["extra"]["text"])
    raise AssertionError("Should reject lost added text")
except ValueError:
    pass
print("TRUNCATION_AND_MISSING_TEXT_GUARDS_OK")
print("STEP24_UNIT_TEST_OK")
