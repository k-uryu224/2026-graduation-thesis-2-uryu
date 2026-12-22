"""No network, weights, GPU, or checkpoint required for these unit tests."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "audit_prompt_tokens", Path(__file__).with_name("audit_prompt_tokens.py")
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

base = "open the top drawer and put the bowl inside"
extra = base + "\nAdditional information: Keep the gripper free."
assert module.extract_prompt({"metadata": {"condition": "base", "original_task": base}}, "base")[0] == base
assert module.extract_prompt({"metadata": {"condition": "extra", "prompt": extra}}, "extra")[0] == extra
try:
    module.extract_prompt({"metadata": {"condition": "base", "prompt": extra}}, "base")
except ValueError:
    pass
else:
    raise AssertionError("Should reject extra in base")
print("SAVED_PROMPT_EXTRACTION_OK")

s, note = module.transformed_text("smolvla", base)
assert s.endswith("\n") and s[:-1] == base
p, note = module.transformed_text("pi05", extra)
assert p.startswith("Task: ") and "State:" in p and p.endswith(";\nAction: ")
x, note = module.transformed_text("xvla", extra)
assert x == extra
print("MODEL_INPUT_TRANSFORMS_OK")

class MockTokenizer:
    truncation_side = "right"
    padding_side = "right"
    is_fast = True
    def __call__(self, text, *, add_special_tokens, truncation, padding,
                 return_offsets_mapping, max_length=None):
        ids = list(range(len(text)))
        offsets = [(i, i+1) for i in range(len(text))]
        if truncation and len(ids) > max_length:
            if self.truncation_side == "right":
                ids, offsets = ids[:max_length], offsets[:max_length]
            else:
                ids, offsets = ids[-max_length:], offsets[-max_length:]
        return {"input_ids": ids, "offset_mapping": offsets}
    def decode(self, ids, skip_special_tokens):
        return "".join(chr(65 + (i % 26)) for i in ids)

res = module.inspect_tokenization(MockTokenizer(), "abcdefgh", 5, "right")
assert res["truncated"] is True
assert res["missing_suffix"] == "fgh"
assert res["retained_text_end_char"] == 5
res = module.inspect_tokenization(MockTokenizer(), "abc", 5, "right")
assert res["truncated"] is False and res["missing_suffix"] == ""
print("TOKEN_TRUNCATION_AND_OFFSET_OK")
print("STEP23_UNIT_TEST_OK")
