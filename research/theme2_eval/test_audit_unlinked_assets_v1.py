#!/usr/bin/env python3
"""Standard-library unit tests; no simulation, VLA inference or image decoding."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from inspect_existing_assets_v1 import collect
import audit_unlinked_assets_v1 as mod


def test_all():
    assert mod.alias_keys('diagnostics/libero10_task09_smolvla_base_v1/frame.png') == {('libero_10', '9')}
    assert mod.alias_keys('libero_goal_task03/pi05_control.json') == {('libero_goal', '3')}
    assert mod.alias_keys('libero_spatial/task0/sample.json') == {('libero_spatial', '0')}
    assert mod.alias_keys('runs/task03_smolvla.png') == set()
    assert mod.alias_keys('runs/libero_goal_task10.json') == {('libero_goal', '10')}
    valid = {('libero_goal', '3'), ('libero_10', '9')}
    assert mod.decide_link(None, {('libero_10', '9')}, valid)[0] == 'path_alias_candidate'
    assert mod.decide_link(('libero_goal', '3'), {('libero_10', '9')}, valid)[0] == 'conflict'
    assert mod.decide_link(None, {('libero_goal', '10')}, valid)[0] == 'out_of_scope_or_conflict'
    print('STEP33_4C_ALIAS_AND_CONFLICT_TEST_OK')

    with tempfile.TemporaryDirectory(prefix='step33_4c_test_') as tmp:
        root = Path(tmp)
        records_dir = root / 'results' / 'theme2_eval'
        inputs_dir = records_dir / 'classification_feasibility'
        inputs_dir.mkdir(parents=True)
        source = inputs_dir / 'step33_2_evidence_v1.json'
        tasks = [{'suite': s, 'task_id': i,
                  'name': f'{s}_synthetic_task_name_{i}', 'instruction': 'Synthetic test only'}
                 for s in ('libero_goal', 'libero_10', 'libero_spatial', 'libero_object')
                 for i in range(10)]
        source.write_text(json.dumps({'tasks': tasks}), encoding='utf-8')
        diag = records_dir / 'diagnostics' / 'libero10_task09_smolvla_base_v1'
        diag.mkdir(parents=True)
        (diag / 'contact_sheet_view1.png').write_bytes(b'not an actual decoded image')
        runs = records_dir / 'runs'
        runs.mkdir()
        (runs / 'pi05_goal_task03.json').write_text(json.dumps({
            'suite': 'libero_goal', 'task_id': 3, 'model': 'pi0.5', 'success': True}), encoding='utf-8')
        (runs / 'libero10_task09_pi05_conflict.json').write_text(json.dumps({
            'suite': 'libero_goal', 'task_id': 3, 'model': 'pi0.5', 'success': False}), encoding='utf-8')
        (runs / 'unlinked_smolvla.png').write_bytes(b'fake image header for no-decode test')
        (runs / 'libero_goal_task10.png').write_bytes(b'fake image header for no-decode test')
        (runs / 'libero_goal_task03_libero10_task09.mp4').write_bytes(b'fake video')
        old = collect(root, source)
        assert old['summary']['assets_recognized'] == 6, old['summary']
        inventory_path = inputs_dir / 'step33_4a_asset_inventory_v1.json'
        inventory_path.write_text(json.dumps(old), encoding='utf-8')
        output = mod.scan(root, source, old)
        summary = output['summary']
        assert summary['assets_recognized'] == 6, summary
        assert summary['original_linked'] == 2, summary
        assert summary['original_unlinked'] == 4, summary
        assert summary['by_resolution']['path_alias_candidate'] == 1, summary
        assert summary['by_resolution']['original_link'] == 1, summary
        assert summary['by_resolution']['conflict'] == 1, summary
        assert summary['by_resolution']['unresolved'] == 1, summary
        assert summary['by_resolution']['out_of_scope_or_conflict'] == 1, summary
        assert summary['by_resolution']['ambiguous_alias'] == 1, summary
        assert output['ad_status'] == 'NOT_ASSESSED'
        print('STEP33_4C_INVENTORY_DRIFT_AND_SCOPE_TEST_OK')
        out_json = inputs_dir / 'step33_4c_path_association_audit_v1.json'
        out_md = inputs_dir / 'step33_4c_path_association_audit_v1.md'
        argv = ['audit_unlinked_assets_v1.py', '--repo-root', str(root),
                '--inventory', str(inventory_path), '--source', str(source)]
        with patch.object(mod, 'EXPECTED_INVENTORY_SHA256', mod.sha256_file(inventory_path)):
            with patch.object(sys, 'argv', argv + ['--dry-run']):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    mod.main()
                assert 'STEP33_4C_DRY_RUN_OK' in buf.getvalue()
                assert not out_json.exists()
            print('STEP33_4C_DRY_RUN_TEST_OK')
            with patch.object(sys, 'argv', argv + ['--output-json', str(out_json),
                                                  '--output-md', str(out_md)]):
                with contextlib.redirect_stdout(io.StringIO()):
                    mod.main()
                assert out_json.is_file() and out_md.is_file()
                assert json.loads(out_json.read_text())['summary']['assets_recognized'] == 6
                with contextlib.redirect_stderr(io.StringIO()):
                    try:
                        mod.main()
                    except SystemExit as exc:
                        assert exc.code != 0
                    else:
                        raise AssertionError('existing output unexpectedly overwritten')
            print('STEP33_4C_WRITE_ONCE_TEST_OK')
    print('STEP33_4C_UNIT_TEST_OK')


if __name__ == '__main__':
    test_all()
