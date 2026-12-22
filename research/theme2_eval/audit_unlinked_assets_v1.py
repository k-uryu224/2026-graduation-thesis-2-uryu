#!/usr/bin/env python3
"""Step 33-4c: conservative read-only provenance audit of existing assets.

Depends on the already-installed Step 33-4a standard-library module.
Does not decode images, replay actions, simulate or run a model. New links
inferred from path tokens are CANDIDATES, never certified episode links.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re

from inspect_existing_assets_v1 import (
    EXTENSIONS, SKIP_DIRS, SKIP_FILE_TOKENS, asset_kind, associate_task,
    infer_model, load_tasks, metadata_from_file, sha256_file,
)

EXPECTED_INVENTORY_SHA256 = '6efbccfe3ae9f8c964ca1380f9642ca5ea9457dd8adc77c70d73ec351a28516d'
ALIAS_RE = re.compile(
    r'(?<![a-z0-9])(?P<suite>libero[_-]?(?:spatial|goal|object|10))'
    r'[/_-]+task[_-]?(?P<id>\d{1,2})(?!\d)', re.IGNORECASE
)


def alias_keys(path):
    found = set()
    for match in ALIAS_RE.finditer(path.lower()):
        raw_suite = match.group('suite').replace('-', '_')
        suite_end = raw_suite.removeprefix('libero_').removeprefix('libero')
        suite = 'libero_' + suite_end
        number = int(match.group('id'))
        found.add((suite, str(number)))
    return found


def decide_link(original, alias_matches, valid_keys):
    """Original conservative association + non-authoritative alias hints."""
    valid_aliases = sorted(alias_matches & valid_keys)
    unknown_aliases = sorted(alias_matches - valid_keys)
    if original and any(k != original for k in alias_matches):
        return 'conflict', None
    if len(valid_aliases) > 1:
        return 'ambiguous_alias', None
    if original is not None:
        return 'original_link', original
    if len(valid_aliases) == 1 and not unknown_aliases:
        return 'path_alias_candidate', valid_aliases[0]
    if unknown_aliases:
        return 'out_of_scope_or_conflict', None
    return 'unresolved', None


def scan(repo, source, inventory, *, max_files=25000):
    if inventory.get('summary', {}).get('task_count') != 40:
        raise ValueError('INVALID_4A_INVENTORY_STOP: expected 40 tasks')
    tasks = load_tasks(source)
    valid_keys = {(t['suite'], t['task_id']) for t in tasks}
    scan_root = repo / 'results' / 'theme2_eval'
    if not scan_root.is_dir():
        raise FileNotFoundError(f'SCAN_ROOT_MISSING_STOP: {scan_root}')
    all_records = []
    by_model = Counter()
    by_kind = Counter()
    by_status = Counter()
    by_status_kind = defaultdict(Counter)
    per_task = defaultdict(lambda: {'original': 0, 'path_candidates': 0, 'conflicts': 0,
                                    'kinds': Counter(), 'models': Counter(), 'samples': []})
    scanned = skipped = 0
    source_real = source.resolve()

    for directory, dirs, filenames in os.walk(scan_root, topdown=True, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not Path(directory, d).is_symlink())
        for fname in sorted(filenames):
            scanned += 1
            if scanned > max_files:
                raise ValueError('SCAN_LIMIT_STOP: inventory cannot be compared')
            path = Path(directory, fname)
            if path.is_symlink() or path.resolve() == source_real:
                continue
            ext = path.suffix.lower()
            if ext not in EXTENSIONS or any(tok in fname for tok in SKIP_FILE_TOKENS):
                skipped += 1
                continue
            try:
                if not path.is_file():
                    continue
                size = path.stat().st_size
            except OSError:
                continue
            rel = path.relative_to(repo).as_posix()
            meta = metadata_from_file(path)
            original = associate_task(rel, meta, tasks)
            aliases = alias_keys(rel)
            status, candidate = decide_link(original, aliases, valid_keys)
            model = infer_model(rel, meta)
            kind = asset_kind(ext)
            by_model[model] += 1
            by_kind[kind] += 1
            by_status[status] += 1
            by_status_kind[status][kind] += 1
            key = original if status == 'conflict' else candidate
            if key is not None:
                s = per_task[key]
                if status == 'original_link':
                    s['original'] += 1
                if status == 'path_alias_candidate':
                    s['path_candidates'] += 1
                s['kinds'][kind] += 1
                s['models'][model] += 1
                if len(s['samples']) < 8:
                    s['samples'].append({'path': rel, 'status': status, 'model': model,
                                         'kind': kind})
            all_records.append({
                'path': rel, 'kind': kind, 'model': model, 'size_bytes': size,
                'original_link': list(original) if original else None,
                'path_aliases': [list(k) for k in sorted(aliases)],
                'status': status, 'candidate_task': list(candidate) if candidate else None,
                'metadata_keys': sorted(meta.keys()),
            })
    orig_linked = sum(x['original_link'] is not None for x in all_records)
    orig_unlinked = len(all_records) - orig_linked
    old = inventory['summary']
    checks = {
        'files_seen': (scanned, old['files_seen']),
        'assets_recognized': (len(all_records), old['assets_recognized']),
        'linked_assets': (orig_linked, old['linked_assets']),
        'unlinked_assets': (orig_unlinked, old['unlinked_assets']),
        'by_kind': (dict(sorted(by_kind.items())), old['by_kind']),
        'by_model': (dict(sorted(by_model.items())), old['by_model']),
    }
    errors = [f'{label}: now={new}, inventory={oldval}'
              for label, (new, oldval) in checks.items() if new != oldval]
    old_links = {(r['suite'], str(r['task_id'])): r['files_count']
                 for r in inventory['task_asset_links']}
    now_links = Counter(tuple(r['original_link']) for r in all_records if r['original_link'])
    for key, old_count in old_links.items():
        if now_links[key] != old_count:
            errors.append(f'task {key}: now={now_links[key]}, inventory={old_count}')
    if errors:
        raise ValueError('INVENTORY_DRIFT_STOP: ' + '; '.join(errors))

    task_rows = []
    for task in tasks:
        key = (task['suite'], task['task_id'])
        s = per_task[key]
        task_rows.append({
            'suite': task['suite'], 'task_id': task['task_id'], 'name': task['name'],
            'original_linked_files': old_links[key],
            'path_alias_candidate_files': s['path_candidates'],
            'kinds_in_current_links_or_candidates': dict(sorted(s['kinds'].items())),
            'models_in_current_links_or_candidates': dict(sorted(s['models'].items())),
            'path_examples': s['samples'],
        })
    return {
        'stage': 'step33_4c_path_alias_evidence_only',
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'classification_rules_version': 'v1.0 unchanged',
        'input_inventory_sha256': sha256_file(repo / 'results/theme2_eval/classification_feasibility/step33_4a_asset_inventory_v1.json'),
        'input_source_sha256': sha256_file(source),
        'limits': {'read_only': True, 'images_decoded': False,
                   'path_aliases_are_only_candidates': True},
        'summary': {
            'files_seen': scanned, 'assets_recognized': len(all_records),
            'original_linked': orig_linked, 'original_unlinked': orig_unlinked,
            'by_model': dict(sorted(by_model.items())),
            'by_kind': dict(sorted(by_kind.items())),
            'by_resolution': dict(sorted(by_status.items())),
            'by_resolution_kind': {k: dict(sorted(v.items())) for k, v in sorted(by_status_kind.items())},
            'tasks_with_original_links': sum(r['original_linked_files'] > 0 for r in task_rows),
            'tasks_with_alias_candidates': sum(r['path_alias_candidate_files'] > 0 for r in task_rows),
        },
        'task_rows': task_rows, 'asset_records': all_records,
        'ad_status': 'NOT_ASSESSED',
        'limitations': [
            'Path aliases are directory/filename provenance hints, not verified image-to-episode links.',
            'A path/model name is not proof of observation by that model or motor competence.',
            'Physical feasibility, visual ambiguity, information necessity and A-D comparison remain untested.',
            'Scanning is limited to results/theme2_eval. Other directories were not inspected.',
        ],
    }


def render_md(result):
    s = result['summary']
    lines = [
        '# 工程33-4③：既存データのパス別対応根拠（再確認）', '',
        '**読み取り専用。分類v1.0は変更しない。パス由来の対応は「候補」であり確定ではない。**', '',
        f"- 33-4a目録 SHA-256: `{result['input_inventory_sha256']}`",
        f"- 33-2根拠 SHA-256: `{result['input_source_sha256']}`",
        f"- 認識ファイル数: {s['assets_recognized']}",
        f"- 従来の対応済み: {s['original_linked']}",
        f"- 従来の未対応: {s['original_unlinked']}",
        f"- 新しいパス名候補: {s['by_resolution'].get('path_alias_candidate', 0)}",
        f"- 依然未対応: {s['by_resolution'].get('unresolved', 0)}",
        f"- 食い違い等: {sum(s['by_resolution'].get(k, 0) for k in ('conflict','ambiguous_alias','out_of_scope_or_conflict'))}",
        f"- 対応の内訳: `{json.dumps(s['by_resolution'], ensure_ascii=False)}`", '',
        '## 既存対応・新しい候補が存在するタスク', '',
        '| Suite | Task ID | 従来の対応 | パス由来の追加候補 | 種類 |',
        '|---|---:|---:|---:|---|',
    ]
    for t in result['task_rows']:
        if t['original_linked_files'] or t['path_alias_candidate_files']:
            kinds = ', '.join(f'{k}:{v}' for k,v in t['kinds_in_current_links_or_candidates'].items())
            lines.append(f"| {t['suite']} | {t['task_id']} | {t['original_linked_files']} | {t['path_alias_candidate_files']} | {kinds} |")
    lines.extend(['', '## 対応別の代表例', ''])
    for status in ('original_link', 'path_alias_candidate', 'conflict', 'ambiguous_alias', 'out_of_scope_or_conflict', 'unresolved'):
        candidates = [r for r in result['asset_records'] if r['status'] == status][:12]
        lines.append(f'### {status} ({s["by_resolution"].get(status, 0)}件)')
        if candidates:
            for item in candidates:
                lines.append(f"- `{item['path']}` / {item['model']} / {item['kind']} / alias={item['path_aliases']}")
        else:
            lines.append('- 該当なし')
        lines.append('')
    lines.extend(['## 解釈上の制限', ''])
    lines.extend(f'- {line}' for line in result['limitations'])
    lines.extend(['', '## 停止条件', '',
                  'この工程ではA〜Dの再判定をせず、追加推論・LIBERO実行・画像内容解析・行動再生・学習・git commit/pushをしない。', ''])
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', default='.')
    parser.add_argument('--inventory', default='results/theme2_eval/classification_feasibility/step33_4a_asset_inventory_v1.json')
    parser.add_argument('--source', default='results/theme2_eval/classification_feasibility/step33_2_evidence_v1.json')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output-json')
    parser.add_argument('--output-md')
    args = parser.parse_args()
    root = Path(args.repo_root).expanduser().resolve()
    inventory_path = (root / args.inventory).resolve()
    source_path = (root / args.source).resolve()
    for path in (inventory_path, source_path):
        if not path.is_file() or not path.is_relative_to(root):
            parser.error(f'INPUT_OUTSIDE_REPO_OR_MISSING_STOP: {path}')
    inventory_sha = sha256_file(inventory_path)
    if inventory_sha != EXPECTED_INVENTORY_SHA256:
        parser.error(f'INVENTORY_SHA_MISMATCH_STOP: {inventory_sha}')
    inventory = json.loads(inventory_path.read_text(encoding='utf-8'))
    if sha256_file(source_path) != inventory['source_sha256']:
        parser.error('SOURCE_SHA_MISMATCH_STOP')
    outputs = []
    if not args.dry_run:
        if not args.output_json or not args.output_md:
            parser.error('Both output paths are required except dry-run')
        outputs = [(root / x).resolve() for x in (args.output_json, args.output_md)]
        if len(set(outputs)) != 2:
            parser.error('OUTPUT_PATHS_DUPLICATED_STOP')
        allowed_dir = (root / 'results/theme2_eval/classification_feasibility').resolve()
        for p in outputs:
            if p.parent != allowed_dir or not p.name.startswith('step33_4c_'):
                parser.error('OUTPUT_OUTSIDE_ALLOWED_DIR_STOP')
            if p.exists() or not p.parent.is_dir():
                parser.error(f'OUTPUT_EXISTS_OR_DIR_MISSING_STOP: {p}')
    result = scan(root, source_path, inventory)
    s = result['summary']
    print('STEP33_4C_INVENTORY_SHA256:', inventory_sha)
    print('STEP33_4C_ASSETS_RECOGNIZED:', s['assets_recognized'])
    print('STEP33_4C_ORIGINAL_LINKED:', s['original_linked'])
    print('STEP33_4C_ORIGINAL_UNLINKED:', s['original_unlinked'])
    print('STEP33_4C_PATH_ALIAS_CANDIDATES:', s['by_resolution'].get('path_alias_candidate', 0))
    print('STEP33_4C_REMAINING_UNRESOLVED:', s['by_resolution'].get('unresolved', 0))
    print('STEP33_4C_CONFLICTS:', s['by_resolution'].get('conflict', 0))
    print('STEP33_4C_BY_RESOLUTION_KIND:', s['by_resolution_kind'])
    print('STEP33_4C_AD_STATUS: NOT_ASSESSED')
    if args.dry_run:
        print('STEP33_4C_DRY_RUN_OK')
        return
    payloads = [json.dumps(result, ensure_ascii=False, indent=2) + '\n', render_md(result)]
    for path, content in zip(outputs, payloads):
        with path.open('x', encoding='utf-8') as f:
            f.write(content)
    print('STEP33_4C_PATH_AUDIT_COMPLETE')


if __name__ == '__main__':
    main()
