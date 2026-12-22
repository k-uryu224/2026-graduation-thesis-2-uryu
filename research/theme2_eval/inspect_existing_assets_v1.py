#!/usr/bin/env python3
"""Step 33-4a: read-only inventory of existing LIBERO result assets.

No VLA, simulator, MuJoCo, LeRobot, or experiment code is imported or executed.
The input JSON is only used to identify known tasks. Binary image/video content
is not opened, decoded, or interpreted.
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import re
from pathlib import Path

IMAGE = {'.png', '.jpg', '.jpeg', '.webp'}
VIDEO = {'.mp4', '.mov', '.avi', '.mkv', '.webm'}
STRUCTURED = {'.json', '.jsonl', '.csv', '.parquet', '.npz', '.npy', '.pkl', '.pickle'}
LOG = {'.log', '.txt'}
EXTENSIONS = IMAGE | VIDEO | STRUCTURED | LOG
SKIP_DIRS = {'.git', '.venv', 'venv', '__pycache__', '.cache', 'checkpoints',
             'checkpoint', 'model_weights', 'huggingface', 'classification_feasibility',
             'task_inventory', 'node_modules'}
# These are analytical source/catalog files, NOT recorded observations.
SKIP_FILE_TOKENS = ('catalog', 'inventory', 'classification', 'feasibility',
                    'source_inspection', 'source_evidence', 'survey', 'audit',
                    'README', 'readme', 'test_')
MODEL_PATTERNS = {
    'SmolVLA': re.compile(r'(?<![a-z0-9])smol[-_]?vla(?![a-z0-9])', re.I),
    'pi0.5': re.compile(r'(?<![a-z0-9])(?:pi[-_]?0[._]?5|pi05|pi0_5)(?![a-z0-9])', re.I),
    'X-VLA': re.compile(r'(?<![a-z0-9])x[-_]?vla(?![a-z0-9])', re.I),
}


def sha256_file(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for buf in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(buf)
    return h.hexdigest()


def canonical_name(value):
    return re.sub(r'[^a-z0-9]+', '_', str(value).lower()).strip('_')


def load_tasks(path):
    data = json.loads(path.read_text(encoding='utf-8'))
    tasks = data.get('tasks') if isinstance(data, dict) else None
    if not isinstance(tasks, list) or len(tasks) != 40:
        raise ValueError('Expected exactly 40 task records in step33_2 evidence JSON')
    result = []
    seen = set()
    for t in tasks:
        for key in ('suite', 'task_id', 'name', 'instruction'):
            if key not in t:
                raise ValueError(f'Task missing required field: {key}')
        ident = (str(t['suite']), str(t['task_id']))
        if ident in seen:
            raise ValueError(f'Duplicate task: {ident}')
        seen.add(ident)
        result.append({'suite': ident[0], 'task_id': ident[1],
                       'name': str(t['name']), 'instruction': str(t['instruction'])})
    return result


def infer_model(path_string, meta=None):
    for model, rx in MODEL_PATTERNS.items():
        if rx.search(path_string):
            return model
    if isinstance(meta, dict):
        for key in ('model', 'model_name', 'policy', 'policy_name', 'policy_id'):
            value = meta.get(key)
            if isinstance(value, str):
                for model, rx in MODEL_PATTERNS.items():
                    if rx.search(value.replace('/', '_')):
                        return model
    return 'UNKNOWN'


def metadata_from_file(path, max_text_bytes=262144):
    """Read small, bounded, non-sensitive metadata fields only."""
    if path.suffix.lower() not in {'.json', '.jsonl'}:
        return {}
    try:
        if path.stat().st_size > max_text_bytes:
            return {}
        if path.suffix.lower() == '.json':
            value = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(value, dict):
                return {}
        else:
            value = {}
            with path.open('r', encoding='utf-8', errors='replace') as f:
                for _, line in zip(range(3), f):
                    try:
                        item = json.loads(line)
                    except (json.JSONDecodeError, ValueError):
                        continue
                    if isinstance(item, dict):
                        value = item
                        break
        if not isinstance(value, dict):
            return {}
        meta = dict(value)
        for k in ('metadata', 'meta', 'config', 'episode'):
            if isinstance(value.get(k), dict):
                for key, val in value[k].items():
                    meta.setdefault(key, val)
        # Retain only scalar fields relevant to task/model provenance.
        allowed = ('task_id', 'task_name', 'task', 'name', 'suite', 'benchmark',
                   'benchmark_name', 'model', 'model_name', 'policy',
                   'policy_name', 'policy_id', 'seed', 'episode_id', 'success')
        return {k: v for k, v in meta.items() if k in allowed and isinstance(v, (str, int, float, bool))}
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return {}


def associate_task(relative_path, metadata, tasks):
    """Strong association only: exact task name in path/metadata OR suite+task_id.

    No inference from suite, mere presence of task_id, or directory alone.
    """
    relative_norm = canonical_name(relative_path)
    task_name = metadata.get('task_name', metadata.get('task', metadata.get('name')))
    meta_name = canonical_name(task_name) if isinstance(task_name, str) else ''
    matches = []
    for task in tasks:
        name_norm = canonical_name(task['name'])
        path_match = bool(name_norm and len(name_norm) >= 16 and
                          re.search(r'(?:^|_)' + re.escape(name_norm) + r'(?:_|$)', relative_norm))
        meta_match = (meta_name == name_norm)
        suite_match = canonical_name(metadata.get('suite', '')) == canonical_name(task['suite'])
        taskid_match = ('task_id' in metadata and str(metadata['task_id']) == task['task_id'])
        if path_match or meta_match or (suite_match and taskid_match):
            matches.append((task['suite'], task['task_id']))
    if len(matches) == 1:
        return matches[0]
    return None


def asset_kind(ext):
    if ext in IMAGE:
        return 'image'
    if ext in VIDEO:
        return 'video'
    if ext in LOG or ext == '.jsonl':
        return 'log'
    return 'structured_data'


def collect(repo_root, source_path, max_files=25000, sample_limit=6):
    tasks = load_tasks(source_path)
    scan_root = repo_root / 'results' / 'theme2_eval'
    if not scan_root.is_dir():
        raise FileNotFoundError(f'Results directory not found: {scan_root}')
    linked = {f"{t['suite']}:{t['task_id']}": {
        'suite': t['suite'], 'task_id': t['task_id'], 'name': t['name'],
        'files_count': 0, 'by_kind': {}, 'by_model': {}, 'example_paths': []
    } for t in tasks}
    scanned = 0
    recognized = 0
    skipped_nonassets = 0
    unlinked = 0
    unlinked_samples = []
    counts_by_kind = collections.Counter()
    counts_by_model = collections.Counter()
    truncated = False
    source_file = source_path.resolve()

    for directory, dirnames, filenames in os.walk(scan_root, topdown=True, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and
                            not Path(directory, d).is_symlink())
        for fname in sorted(filenames):
            scanned += 1
            if scanned > max_files:
                truncated = True
                break
            p = Path(directory, fname)
            if p.is_symlink() or p.resolve() == source_file:
                continue
            ext = p.suffix.lower()
            if ext not in EXTENSIONS or any(tok in fname for tok in SKIP_FILE_TOKENS):
                skipped_nonassets += 1
                continue
            try:
                stat = p.stat()
                if not p.is_file():
                    continue
            except OSError:
                continue
            recognized += 1
            rel = p.relative_to(repo_root).as_posix()
            metadata = metadata_from_file(p)
            task_key = associate_task(rel, metadata, tasks)
            model = infer_model(rel, metadata)
            kind = asset_kind(ext)
            counts_by_kind[kind] += 1
            counts_by_model[model] += 1
            if task_key is None:
                unlinked += 1
                if len(unlinked_samples) < sample_limit * 3:
                    unlinked_samples.append({'path': rel, 'kind': kind, 'model': model,
                                             'size_bytes': stat.st_size,
                                             'metadata_keys': sorted(metadata)})
            else:
                record = linked[f'{task_key[0]}:{task_key[1]}']
                record['files_count'] += 1
                record['by_kind'][kind] = record['by_kind'].get(kind, 0) + 1
                record['by_model'][model] = record['by_model'].get(model, 0) + 1
                if len(record['example_paths']) < sample_limit:
                    record['example_paths'].append({'path': rel, 'kind': kind,
                                                    'model': model, 'size_bytes': stat.st_size,
                                                    'metadata_keys': sorted(metadata)})
        if truncated:
            break

    return {
        'stage': 'step33_4a_existing_asset_provenance_inventory_only',
        'created_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'rules_version': 'v1.0 unchanged',
        'source_path': str(source_path),
        'source_sha256': sha256_file(source_path),
        'scan_root': str(scan_root),
        'scan_scope': 'results/theme2_eval only; no symlinks; excludes catalog and survey files',
        'limits': {'max_scanned_files': max_files, 'scan_truncated': truncated,
                   'metadata_read_limit_bytes': 262144, 'examples_per_task': sample_limit},
        'summary': {'task_count': len(tasks), 'files_seen': min(scanned, max_files),
                    'assets_recognized': recognized, 'other_files_skipped': skipped_nonassets,
                    'linked_assets': recognized - unlinked, 'unlinked_assets': unlinked,
                    'tasks_with_linked_assets': sum(v['files_count'] > 0 for v in linked.values()),
                    'by_kind': dict(sorted(counts_by_kind.items())),
                    'by_model': dict(sorted(counts_by_model.items()))},
        'task_asset_links': list(linked.values()),
        'unlinked_asset_samples': unlinked_samples,
        'meaning_limitations': [
            'An asset filename or log reference is not proof that a model observed it.',
            'Associations are provenance candidates, not verified episode-to-image mappings.',
            'A model label in a path is not proof that all three models can execute a task.',
            'An asset inventory does not establish A-D information necessity or behavior contrast.',
            'Images/videos are not decoded, and trajectories are not replayed.',
            'Unlinked assets may contain valid records; do not treat missing matches as missing data.',
        ],
        'assessment_status': 'NOT_ASSESSED; no A-D verdicts changed'
    }


def render_md(result):
    s = result['summary']
    lines = [
        '# Step 33-4a: Existing image and action-log provenance inventory', '',
        '**Read-only source inventory. Not a VLA evaluation. A-D v1.0 unchanged.**', '',
        f"- Source SHA256: `{result['source_sha256']}`",
        f"- Files examined: {s['files_seen']}",
        f"- Candidate asset files: {s['assets_recognized']}",
        f"- Task-linked asset files: {s['linked_assets']}",
        f"- Unlinked candidate asset files: {s['unlinked_assets']}",
        f"- Tasks with linked assets: {s['tasks_with_linked_assets']} / 40",
        f"- Scan truncated: {result['limits']['scan_truncated']}", '',
        '## Counts by kind and model', '',
        f"- Kind: `{json.dumps(s['by_kind'], ensure_ascii=False, sort_keys=True)}`",
        f"- Model: `{json.dumps(s['by_model'], ensure_ascii=False, sort_keys=True)}`", '',
        '## Task linkage summary', '',
        '| Suite | Task ID | Linked files | Models in filenames/metadata | Sample kinds |',
        '|---|---:|---:|---|---|',
    ]
    for t in result['task_asset_links']:
        models = ', '.join(sorted(t['by_model'])) or '-'
        kinds = ', '.join(f'{k}:{v}' for k, v in sorted(t['by_kind'].items())) or '-'
        lines.append(f"| {t['suite']} | {t['task_id']} | {t['files_count']} | {models} | {kinds} |")
    lines.extend(['', '## Sample unresolved asset paths (metadata only)', ''])
    if result['unlinked_asset_samples']:
        for item in result['unlinked_asset_samples']:
            lines.append(f"- `{item['path']}` ({item['kind']}, model={item['model']})")
    else:
        lines.append('No unresolved asset samples.')
    lines.extend(['', '## Limitations', ''])
    for message in result['meaning_limitations']:
        lines.append(f'- {message}')
    lines.extend(['', '## Stop condition', '',
                  'Do not modify A-D verdicts or create conditions/prompts. '
                  'Return the generated JSON and Markdown for source-grounded analysis.'])
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', default='.', help='Existing repository root')
    parser.add_argument('--source', default='results/theme2_eval/classification_feasibility/step33_2_evidence_v1.json')
    parser.add_argument('--max-files', type=int, default=25000)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output-json')
    parser.add_argument('--output-md')
    args = parser.parse_args()
    if args.max_files < 1 or args.max_files > 200000:
        parser.error('--max-files must be 1..200000')
    root = Path(args.repo_root).expanduser().resolve()
    source = Path(args.source).expanduser()
    if not source.is_absolute():
        source = root / source
    if not source.is_file():
        parser.error(f'Source evidence JSON missing: {source}')
    if not args.dry_run and (not args.output_json or not args.output_md):
        parser.error('Both --output-json and --output-md are required when saving')

    paths = []
    if not args.dry_run:
        paths = [Path(args.output_json).expanduser(), Path(args.output_md).expanduser()]
        paths = [p if p.is_absolute() else root / p for p in paths]
        if paths[0] == paths[1]:
            parser.error('Outputs must be distinct files')
        for p in paths:
            if p.exists():
                parser.error(f'EXISTING_OUTPUT_STOP: {p}')
            if not p.parent.is_dir():
                parser.error(f'OUTPUT_PARENT_MISSING_STOP: {p.parent}')
    result = collect(root, source, max_files=args.max_files)
    s = result['summary']
    print('STEP33_4A_SOURCE_SHA256:', result['source_sha256'])
    print('STEP33_4A_TASK_COUNT:', s['task_count'])
    print('STEP33_4A_FILES_SEEN:', s['files_seen'])
    print('STEP33_4A_ASSETS_RECOGNIZED:', s['assets_recognized'])
    print('STEP33_4A_TASKS_WITH_LINKED_ASSETS:', s['tasks_with_linked_assets'])
    print('STEP33_4A_BY_KIND:', s['by_kind'])
    print('STEP33_4A_BY_MODEL:', s['by_model'])
    print('STEP33_4A_UNLINKED_ASSETS:', s['unlinked_assets'])
    print('STEP33_4A_SCAN_TRUNCATED:', result['limits']['scan_truncated'])
    print('STEP33_4A_AD_STATUS: NOT_ASSESSED')
    if args.dry_run:
        print('STEP33_4A_DRY_RUN_OK')
        return
    payloads = [json.dumps(result, ensure_ascii=False, indent=2) + '\n', render_md(result)]
    for p, content in zip(paths, payloads):
        with p.open('x', encoding='utf-8') as f:
            f.write(content)
    print('STEP33_4A_INVENTORY_COMPLETE')


if __name__ == '__main__':
    main()
