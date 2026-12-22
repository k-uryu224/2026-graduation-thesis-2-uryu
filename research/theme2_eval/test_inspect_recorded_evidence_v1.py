#!/usr/bin/env python3
"""Unit tests for Step 33-4d. No robot components or GPU needed."""
import hashlib
import json
import tempfile
from pathlib import Path
from inspect_recorded_evidence_v1 import (
    AUDIT_REL, AUDIT_SHA256, matched_targets, model_from_text,
    inspect_structured, scan, create_new
)


def main():
    assert matched_targets('diagnostics/libero10_task09_smolvla_base_v1/contact_sheet_view1.png') == [('libero_10', 9)]
    assert matched_targets('candidate_baseline/libero_goal_task03/xvla_run.json') == [('libero_goal', 3)]
    assert matched_targets('recorder_smoke/pi05_libero_spatial_task0.json') == [('libero_spatial', 0)]
    assert matched_targets('token_audit/goal03_v2.json') == []
    assert model_from_text('results/pi05_libero_spatial_task0.json') == ['pi0.5']
    assert model_from_text('goal03_xvla_run.json') == ['X-VLA']
    assert model_from_text('libero10_task09_smolvla_base_v1') == ['SmolVLA']
    print('STEP33_4D_ALIAS_MATCH_TEST_OK')

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        rec = root / 'log.json'
        rec.write_text(json.dumps({'suite':'libero_goal','task_id':3,'model':'SmolVLA','seed':42,'success':False,
                                   'trajectory':[{'action':[0,1,2]}], 'observations':{'wrist_image':'image.png'}}))
        obj = inspect_structured(rec)
        assert obj['inspection'] == 'bounded_schema_only'
        assert obj['metadata_scalars']['seed'] == 42
        assert obj['field_presence']['action_named_fields']
        assert obj['field_presence']['observation_named_fields']
        assert obj['field_presence']['success_named_fields']
        print('STEP33_4D_SCHEMA_INSPECTION_TEST_OK')

        output = root / 'new.json'
        create_new(output, b'hello')
        try:
            create_new(output, b'other')
            raise AssertionError('write-once guard failed')
        except FileExistsError:
            assert output.read_bytes() == b'hello'
        print('STEP33_4D_WRITE_ONCE_GUARD_TEST_OK')
    print('STEP33_4D_UNIT_TEST_OK')


if __name__ == '__main__':
    main()
