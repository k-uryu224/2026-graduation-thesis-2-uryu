#!/usr/bin/env python3
"""Standard-library self-tests: no VLA/robot/simulator imports."""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from inspect_existing_assets_v1 import (
    associate_task, canonical_name, collect, infer_model, load_tasks,
)


def test_all():
    with tempfile.TemporaryDirectory(prefix='step33_4a_test_') as folder:
        root = Path(folder)
        source_dir = root / 'results' / 'theme2_eval' / 'classification_feasibility'
        source_dir.mkdir(parents=True)
        tasks = []
        for suite in ('libero_spatial', 'libero_goal', 'libero_10', 'libero_object'):
            for i in range(10):
                tasks.append({'suite': suite, 'task_id': i,
                              'name': f'{suite}_sample_task_number_{i}',
                              'instruction': f'do sample task {i}'})
        source = source_dir / 'step33_2_evidence_v1.json'
        source.write_text(json.dumps({'tasks': tasks}), encoding='utf-8')
        assert len(load_tasks(source)) == 40
        assert canonical_name('LIBERO Goal-3') == 'libero_goal_3'
        assert infer_model('result/SmolVLA/run01') == 'SmolVLA'
        assert infer_model('result/pi0.5/run01') == 'pi0.5'
        assert infer_model('result/x_vla/run01') == 'X-VLA'
        assert associate_task('libero_goal/0.json', {'task_id': 0}, load_tasks(source)) is None
        assets = root / 'results' / 'theme2_eval' / 'runs'
        assets.mkdir(parents=True)
        (assets / 'libero_goal_sample_task_number_3_SmolVLA.png').write_bytes(b'not decoded')
        (assets / 'pi05_run.json').write_text(json.dumps({'suite': 'libero_10', 'task_id': 5,
                                                         'model_name': 'pi0.5'}), encoding='utf-8')
        (assets / 'generic.mp4').write_bytes(b'not decoded')
        # This analytical report must not be misclassified as observed data.
        (source_dir / 'classification_analysis.json').write_text(json.dumps({'task_id': 3}), encoding='utf-8')
        result = collect(root, source)
        assert result['summary']['assets_recognized'] == 3, result['summary']
        assert result['summary']['linked_assets'] == 2, result['summary']
        assert result['summary']['unlinked_assets'] == 1, result['summary']
        by_task = {(v['suite'], v['task_id']): v for v in result['task_asset_links']}
        assert by_task[('libero_goal', '3')]['files_count'] == 1
        assert by_task[('libero_10', '5')]['files_count'] == 1
        print('STEP33_4A_ASSOCIATION_AND_SCOPE_TEST_OK')
        script = Path(__file__).parent / 'inspect_existing_assets_v1.py'
        out_json = source_dir / 'step33_4a_inventory_v1.json'
        out_md = source_dir / 'step33_4a_inventory_v1.md'
        def run(*params):
            return subprocess.run([sys.executable, str(script), '--repo-root', str(root),
                                   '--source', str(source), *params], capture_output=True,
                                  text=True)
        preview = run('--dry-run')
        assert preview.returncode == 0, preview.stderr
        assert 'STEP33_4A_DRY_RUN_OK' in preview.stdout
        assert not out_json.exists() and not out_md.exists()
        print('STEP33_4A_DRY_RUN_TEST_OK')
        first = run('--output-json', str(out_json), '--output-md', str(out_md))
        assert first.returncode == 0, first.stderr
        assert 'STEP33_4A_INVENTORY_COMPLETE' in first.stdout
        assert json.loads(out_json.read_text())['summary']['assets_recognized'] == 3
        second = run('--output-json', str(out_json), '--output-md', str(out_md))
        assert second.returncode != 0
        assert 'EXISTING_OUTPUT_STOP' in second.stderr
        print('STEP33_4A_WRITE_ONCE_GUARD_TEST_OK')
        print('STEP33_4A_UNIT_TEST_OK')


if __name__ == '__main__':
    test_all()
