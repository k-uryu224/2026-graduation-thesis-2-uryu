"""CPU-only, network-free Step25 checks. No VLA, GPU or LIBERO env loaded."""
import json
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

import run_candidate_baseline as baseline_mod
from run_goal03_seeded_v2 import (
    seed_everything, SeededGuardedRecorder, digest, preflight,
)
from compare_seeded_repeats import compare
from audit_goal03_prompt_v2 import make_condition_prompts


def expect_error(fn, exception):
    try:
        fn()
    except exception:
        return
    raise AssertionError("An invalid condition did not raise")


def check_seed():
    seed_everything(123)
    a = (random.random(), float(np.random.rand()), torch.randn(3).clone())
    seed_everything(123)
    b = (random.random(), float(np.random.rand()), torch.randn(3).clone())
    assert a[0] == b[0] and a[1] == b[1] and torch.equal(a[2], b[2])
    print("PYTHON_NUMPY_TORCH_SEED_OK")


def check_reset():
    reference = {"qpos": [0., 1.], "qvel": [0., 0.],
                 "init_state_id_after_explicit_reset": 1}
    class FakeEnv:
        def __init__(self):
            self.received = None
        def reset(self, **kwargs):
            self.received = kwargs.get("seed")
            return {"observation": 0}, {}
        def close(self):
            pass
    original = baseline_mod.initial_state_from_environment
    baseline_mod.initial_state_from_environment = lambda env: reference.copy()
    try:
        env = FakeEnv()
        wrapped = SeededGuardedRecorder(env, reference, env_seed=42, policy_seed=123)
        wrapped.reset()
        assert env.received == 42 and wrapped.seeded_reset_calls == 1
        assert wrapped.initial_diffs["qpos_max_abs_diff"] == 0
        expect_error(lambda: wrapped.reset(seed=41), ValueError)
    finally:
        baseline_mod.initial_state_from_environment = original
    print("SMOLVLA_RESET_SEED_INJECTION_OK")


def check_preflight():
    original="open the top drawer and put the bowl inside"
    config = {
        "schema_version": 2, "suite": "libero_goal", "task_id": 3,
        "version_label": "goal03_short_prompts_v2",
        "conditions": {
            "control": {"text": "The wooden cabinet has three drawers. The black bowl is on the table."},
            "extra": {"text": "The top drawer starts closed. Pulling it requires a free gripper."},
        },
    }
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        cfg=root/"config.json"; cfg.write_text(json.dumps(config),encoding="utf-8")
        catalog=root/"catalog.json"; catalog.write_text(json.dumps({
            "task_order_index":0,
            "suites":[{"name":"libero_goal","tasks":[{"task_id":3,"instruction":original}]}]
        }),encoding="utf-8")
        bases=root/"bases"; bases.mkdir()
        (bases/"xvla_base.json").write_text(json.dumps({"success":True,"steps":173,
            "metadata":{"model":"xvla","suite":"libero_goal","task_id":3,
            "condition":"base","task_description":original,"max_steps":280,
            "initial_state":{"qpos":[0,1],"qvel":[0,0]}}
        }),encoding="utf-8")
        prompt=make_condition_prompts(original,config)["extra"]
        token_file=root/"audit.json"
        audit={"config_sha256": __import__("hashlib").sha256(cfg.read_bytes()).hexdigest(),
               "models":{"xvla":{"conditions":{"extra":{
                   "final_prompt":prompt,"final_prompt_sha256":digest(prompt),
                   "truncated":False,"full_token_count":32,
                   "retained_token_count":32,"max_length":50
               }}}}}
        token_file.write_text(json.dumps(audit),encoding="utf-8")
        res=preflight("xvla","extra",cfg,token_file,catalog,bases)
        assert res["token_count"]==32 and res["prompt"]==prompt
        audit["models"]["xvla"]["conditions"]["extra"]["truncated"]=True
        token_file.write_text(json.dumps(audit),encoding="utf-8")
        expect_error(lambda: preflight("xvla","extra",cfg,token_file,catalog,bases),ValueError)
    print("TOKEN_AUDIT_AND_PROMPT_GUARD_OK")


def check_compare():
    a={"metadata":{"model":"xvla","condition":"base","suite":"libero_goal",
        "task_id":3,"max_steps":280,"policy_seed":42,"environment_reset_seed":42,
        "supplied_instruction_sha256":"abc","condition_config_sha256":"def",
        "replicate":1,"initial_state":{"qpos":[0.,1.],"qvel":[0.,0.]}},
        "steps":1,"success":True,"trajectory":[{"environment_action_7d":[0.]*7}]}
    b=json.loads(json.dumps(a)); b["metadata"]["replicate"]=2
    assert compare(a,b)["reproducibility_observed_at_tolerance"] is True
    b["trajectory"][0]["environment_action_7d"][0]=0.2
    result=compare(a,b)
    assert result["first_action_difference_step"]==0
    assert result["reproducibility_observed_at_tolerance"] is False
    b["metadata"]["policy_seed"]=43
    expect_error(lambda: compare(a,b), ValueError)
    print("REPEAT_COMPARISON_VALIDATION_OK")


if __name__ == "__main__":
    check_seed()
    check_reset()
    check_preflight()
    check_compare()
    print("STEP25_UNIT_TEST_OK")
