#!/usr/bin/env python3
"""Standard-library-only unit tests; no VLA or simulator imports."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import audit_goal03_trace_readiness_v1 as module
from audit_goal03_trace_readiness_v1 import (
    SOURCE, SOURCE_SHA, collect, create_new, describe_action,
    field_matches, hint_from_path, inspect_record,
)


def main():
    assert describe_action([[1, 2, 3], [2, 3, 4]])['length'] == 2
    assert hint_from_path('instruction_pilot/libero_goal_task03_v2/pi05_extra.json') == ['extra']
    assert not hint_from_path('some/persistent_baseline_record.json')
    rec = {'metadata': {'seed': 42, 'condition': 'base'}, 'instruction': 'original',
           'trajectory': [[0.1] * 7, [0.2] * 7], 'initial_qpos': [0.0, 1.0],
           'success': True}
    match = field_matches(rec)
    assert any(k == 'action' and p == 'trajectory' for k, p, v in match)
    assert any(k == 'seed' and v == 42 for k, p, v in match)
    with TemporaryDirectory() as td:
        d = Path(td)
        test = d / 'run.json'
        test.write_text(json.dumps(rec))
        out = inspect_record(test)
        assert out['seed_values'][0]['value'] == 42
        assert out['action_summaries'][0]['length'] == 2
        assert out['instruction_hashes']
        assert out['initial_state_hashes']
        print('STEP33_4E_CONTENT_SHAPE_TEST_OK')
        file = d / 'fresh.json'
        create_new(file, b'first')
        try:
            create_new(file, b'second')
            raise AssertionError('overwrite guard failed')
        except FileExistsError:
            assert file.read_bytes() == b'first'
        print('STEP33_4E_WRITE_ONCE_TEST_OK')
        root = d / 'repo'
        src = root / SOURCE
        src.parent.mkdir(parents=True)
        # A mismatching source MUST stop before examining source files.
        src.write_text('{"files": []}')
        try:
            collect(root)
            raise AssertionError('source guard failed')
        except ValueError as exc:
            assert 'SOURCE_SHA_MISMATCH_STOP' in str(exc)
        print('STEP33_4E_SOURCE_INTEGRITY_TEST_OK')

        # End-to-end success with a synthetic, strictly local fixture.
        good_log_rel = 'results/theme2_eval/instruction_pilot/libero_goal_task03_v2/pi05_extra.json'
        good_log = root / good_log_rel
        good_log.parent.mkdir(parents=True)
        good_log.write_text(json.dumps({'metadata': {'suite': 'libero_goal', 'task_id': 3,
                          'model': 'pi0.5', 'seed': 42, 'condition': 'EXTRA'},
                          'instruction': 'existing archived instruction',
                          'actions': [[0.0] * 7, [0.1] * 7]}))
        src.write_text(json.dumps({'files': [{
            'relative_path': good_log_rel,
            'candidate_task_links': [{'suite': 'libero_goal', 'task_id': 3}],
            'kind': 'structured_file', 'model_from_metadata': ['pi0.5'],
            'metadata_task_consistent': True,
        }]}))
        original = module.SOURCE_SHA
        try:
            module.SOURCE_SHA = hashlib.sha256(src.read_bytes()).hexdigest()
            check = collect(root)
        finally:
            module.SOURCE_SHA = original
        assert check['candidate_structured_files'] == 1
        assert check['field_availability']['action'] == 1
        assert check['field_availability']['seed'] == 1
        assert check['A_to_D_status'] == 'NOT_ASSESSED'
        print('STEP33_4E_END_TO_END_TEST_OK')
    print('STEP33_4E_UNIT_TEST_OK')

if __name__ == '__main__':
    main()
