"""Synthetic schema fixtures only: no actual task, prompt or simulation."""
import copy
import hashlib
import json
import unittest
from pathlib import Path
from research.reasoning_transfer.validation import validate, validate_episode, ValidationError


def fixture():
    proposition = dict(info_id="i1",claim="fixture-label",labels=["A"],
        origin="external_reasoning",source_type="external_model",source_ref="fixture-source",
        form="language",truth="unknown",truth_evidence=None,confidence=None,reflection_targets=[])
    trial = dict(schema_version="1.0",classification_version="1.0",run_id="fixture-1",
        model="smolvla",checkpoint="fixture-model",checkpoint_revision=None,
        adapter_revision=None,environment_revision=None,suite="fixture-suite",task_id=0,
        condition_id="fixture-condition",pair_id="fixture-pair",policy_seed=42,environment_seed=42,
        max_steps=2,initial_state=dict(index=0,qpos=[0.0,1.0],qvel=[0.0]),
        control_mode="relative",original_instruction="fixture",supplied_instruction="fixture",
        supplied_instruction_sha256=hashlib.sha256(b"fixture").hexdigest(),
        information=[proposition],environment_metadata=None)
    call = dict(run_id="fixture-1",policy_call_id="call-1",step=1,rendered_text=None,
        input_ids=[1,2],attention_mask=[1,1],token_limit=48,truncation_side="left",
        original_instruction_retention="retained",original_instruction_evidence="fixture-evidence",
        information_retention=[dict(info_id="i1",status="retained",evidence="fixture-evidence")],
        capture_status="actual",new_action_chunk=True)
    def state(i):
        return dict(state_index=i,qpos=[float(i),1.0],qvel=[0.0],
            robot_state_ref=None,scene_state_ref=None,contact_ref=None)
    def step(i):
        return dict(run_id="fixture-1",step=i,policy_call_id="call-1",
            observation_refs=[dict(state_index=i-1,view_id="view-1",
                artifact=dict(path=f"observations/{i}.png",sha256="a"*64))],
            state_before=state(i-1),state_after=state(i),native_action=[0.0]*20,
            environment_action_7d=[0.0]*7,reward=0.0,terminated=i==2,truncated=False,
            environment_success=i==2)
    outcome = dict(run_id="fixture-1",status="completed",steps=2,environment_success=True,
        stop_reason="terminated",terminal_state_before_reset=True,error_message=None)
    return trial,[call],[step(1),step(2)],outcome


class ContractTests(unittest.TestCase):
    def test_model_native_dimensions_not_forced(self):
        for model,mode,n in (("smolvla","relative",7),("pi05","relative",7),("xvla","absolute",20)):
            t,c,s,o=fixture()
            t.update(model=model,control_mode=mode)
            for x in s: x["native_action"]=[0.0]*n
            validate_episode(t,c,s,o)

    def test_labels_and_origin_independent(self):
        t,*_=fixture()
        for labels in (["A"],["B"],["C"],["D"],["A","B"],["OUT"],["HOLD"]):
            t["information"][0]["labels"]=labels
            t["information"][0]["origin"]="direct_instruction"
            validate("trial",t)
        for bad in (["A","OUT"],["HOLD","B"],["A","A"],["E"],[]):
            t["information"][0]["labels"]=bad
            with self.assertRaises(ValidationError): validate("trial",t)

    def test_source_and_truth_evidence(self):
        t,*_=fixture()
        t["information"][0]["source_ref"]=None
        with self.assertRaises(ValidationError): validate("trial",t)
        t["information"][0]["origin"]="unknown"
        t["information"][0]["truth"]="verified_true"
        with self.assertRaises(ValidationError): validate("trial",t)

    def test_invalid_prompt_digest(self):
        t,*_=fixture()
        t["supplied_instruction_sha256"]="0"*64
        with self.assertRaises(ValidationError): validate("trial",t)

    def test_seed_and_version_validation(self):
        for field,bad in (("policy_seed",True),("environment_seed",-1),("classification_version","2.0")):
            t,*_=fixture()
            t[field]=bad
            with self.assertRaises(ValidationError): validate("trial",t)

    def test_invalid_token_capture(self):
        for field,bad in (("attention_mask",[1]),("token_limit",1),("input_ids",None),
                          ("capture_status","unavailable"),("original_instruction_evidence",None)):
            _,c,_,_=fixture()
            c[0][field]=bad
            with self.assertRaises(ValidationError): validate("policy_call",c[0])

    def test_unavailable_token_capture_is_not_retention(self):
        _,c,_,_=fixture()
        x=c[0]
        x.update(capture_status="unavailable",input_ids=None,attention_mask=None,
                 original_instruction_retention="unknown",original_instruction_evidence=None)
        x["information_retention"][0].update(status="unknown",evidence=None)
        validate("policy_call",x)
        x["information_retention"][0]["status"]="retained"
        with self.assertRaises(ValidationError): validate("policy_call",x)

    def test_environment_action_dimension_and_non_finite(self):
        for action in ([0.0]*20,[float("nan")]*7,[float("inf")]*7,[True]*7):
            _,_,s,_=fixture()
            s[0]["environment_action_7d"]=action
            with self.assertRaises(ValidationError): validate("step",s[0])

    def test_observation_index_and_relative_path(self):
        _,_,s,_=fixture()
        x=s[0]["observation_refs"][0]
        x["state_index"]=1
        with self.assertRaises(ValidationError): validate("step",s[0])
        x["state_index"]=0
        for bad in ("../x","/root/x","a/../x","C:/x","a\\b"):
            x["artifact"]["path"]=bad
            with self.assertRaises(ValidationError): validate("step",s[0])

    def test_state_continuity(self):
        t,c,s,o=fixture()
        s[1]["state_before"]["qpos"][0]=9.0
        with self.assertRaises(ValidationError): validate_episode(t,c,s,o)

    def test_initial_state_index_vs_step_index(self):
        t,c,s,o=fixture()
        t["initial_state"]["index"]=17
        validate_episode(t,c,s,o) # initial-state ID is not time index

    def test_mismatched_run_call_or_info_id(self):
        for variant in ("run","call","info"):
            t,c,s,o=fixture()
            if variant=="run": s[0]["run_id"]="other"
            if variant=="call": s[0]["policy_call_id"]="missing"
            if variant=="info": c[0]["information_retention"][0]["info_id"]="missing"
            with self.assertRaises(ValidationError): validate_episode(t,c,s,o)

    def test_terminal_no_autoreset_and_success_consistency(self):
        for field,bad in (("terminal_state_before_reset",False),("environment_success",False),
                          ("stop_reason","max_steps"),("steps",1)):
            t,c,s,o=fixture()
            o[field]=bad
            with self.assertRaises(ValidationError): validate_episode(t,c,s,o)
        t,c,s,o=fixture()
        s[0]["terminated"]=True
        with self.assertRaises(ValidationError): validate_episode(t,c,s,o)

    def test_max_steps_failure_is_valid(self):
        t,c,s,o=fixture()
        s[-1].update(terminated=False,environment_success=False)
        o.update(environment_success=False,stop_reason="max_steps",terminal_state_before_reset=None)
        validate_episode(t,c,s,o)

    def test_error_not_misclassified_as_failure(self):
        t,c,s,o=fixture()
        o.update(status="error",stop_reason="error",steps=0,environment_success=None,
                 terminal_state_before_reset=None,error_message="fixture error")
        validate_episode(t,[],[],o)
        o["environment_success"]=False
        with self.assertRaises(ValidationError): validate_episode(t,[],[],o)

    def test_assessment_independent_of_task_success(self):
        def judgment(status="not_assessed"):
            return dict(status=status,evidence=[],rationale=None)
        a=dict(run_id="fixture-1",criterion_id="fixture-criterion",info_ids=["i1"],comparison_run_ids=[],
               **{k:judgment() for k in ("input_retention","behavior_response","semantic_alignment",
                 "execution_achievement","mechanism","basic_operation")})
        validate("assessment",a)
        a["execution_achievement"]=dict(status="pass",evidence=["fixture-outcome"],rationale="fixture")
        validate("assessment",a)
        a["semantic_alignment"]=dict(status="pass",evidence=["fixture-comparison"],rationale="fixture")
        with self.assertRaises(ValidationError): validate("assessment",a)
        a["input_retention"]=copy.deepcopy(a["semantic_alignment"])
        a["behavior_response"]=copy.deepcopy(a["semantic_alignment"])
        a["comparison_run_ids"]=["fixture-2"]
        validate("assessment",a)
        self.assertEqual(a["mechanism"]["status"],"not_assessed")

    def test_json_roundtrip_and_unknown_fields(self):
        t,c,s,o=json.loads(json.dumps(fixture()))
        validate_episode(t,c,s,o)
        t["typo"]=1
        with self.assertRaises(ValidationError): validate("trial",t)


if __name__ == "__main__":
    unittest.main()
