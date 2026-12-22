#!/usr/bin/env python3
"""Step 33-4d: read-only inventory of existing recorded evidence.

No VLA, simulator, image decoding, action replay, or classification scoring.
Only scans an explicitly scoped results tree, validates the preceding audit,
and writes fresh reports with exclusive creation.
"""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sys

AUDIT_REL = Path('results/theme2_eval/classification_feasibility/step33_4c_path_association_audit_v1.json')
AUDIT_SHA256 = '669941878a12b574aa251fcbd79390f67960212f40681ea55c07b5920b777037'
RESULTS_REL = Path('results/theme2_eval')
DEFAULT_JSON = RESULTS_REL / 'classification_feasibility/step33_4d_log_schema_audit_v1.json'
DEFAULT_MD = RESULTS_REL / 'classification_feasibility/step33_4d_log_schema_audit_v1.md'

TARGETS = [
    ('libero_spatial', 0, re.compile(r'libero[_-]?spatial[_-]?task[_-]?0{1,2}(?![0-9])', re.I)),
    ('libero_goal', 3, re.compile(r'libero[_-]?goal[_-]?task[_-]?0?3(?![0-9])', re.I)),
    ('libero_10', 3, re.compile(r'libero[_-]?10[_-]?task[_-]?0?3(?![0-9])', re.I)),
    ('libero_10', 9, re.compile(r'libero[_-]?10[_-]?task[_-]?0?9(?![0-9])', re.I)),
    ('libero_goal', 5, re.compile(r'libero[_-]?goal[_-]?task[_-]?0?5(?![0-9])', re.I)),
    ('libero_10', 6, re.compile(r'libero[_-]?10[_-]?task[_-]?0?6(?![0-9])', re.I)),
]
IMAGES = {'.png', '.jpg', '.jpeg', '.webp', '.bmp'}
STRUCTURED = {'.json', '.jsonl', '.csv', '.tsv', '.npy', '.npz', '.parquet'}
ACTION_KEYS = {'action', 'actions', 'action_sequence', 'action_trace', 'action_trajectory', 'policy_actions', 'executed_actions', 'trajectory', 'steps', 'commanded_actions'}
OBS_KEYS = {'observation', 'observations', 'image', 'images', 'image_path', 'image_paths', 'camera', 'cameras', 'frames', 'video', 'rgb', 'wrist_image'}
SEED_KEYS = {'seed', 'random_seed', 'task_seed'}
SUCCESS_KEYS = {'success', 'task_success', 'is_success', 'completed', 'done'}
MODEL_KEYS = {'model', 'model_name', 'policy', 'policy_name'}
LIMIT_JSON_BYTES = 4_000_000
LIMIT_FILES = 20000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def matched_targets(path: str):
    return [(s, i) for s, i, rx in TARGETS if rx.search(path)]


def model_from_text(s: str):
    s = s.lower()
    hits = []
    if re.search(r'smol[_-]?vla', s):
        hits.append('SmolVLA')
    if re.search(r'(?<![a-z0-9])x[_-]?vla(?![a-z0-9])', s) or re.search(r'(?<![a-z0-9])xvla(?![a-z0-9])', s):
        hits.append('X-VLA')
    if re.search(r'pi0[._-]?5', s) or re.search(r'pi05', s):
        hits.append('pi0.5')
    return sorted(set(hits))


def field_paths(obj, max_depth=5, max_paths=160):
    out = []
    def walk(x, prefix='', depth=0):
        if depth >= max_depth or len(out) >= max_paths:
            return
        if isinstance(x, dict):
            for k, v in x.items():
                if len(out) >= max_paths:
                    break
                path = prefix + '.' + str(k) if prefix else str(k)
                out.append((str(k).lower(), path))
                if isinstance(v, (dict, list)):
                    walk(v, path, depth+1)
        elif isinstance(x, list) and x:
            walk(x[0], prefix + '[0]', depth+1)
    walk(obj)
    return out


def scalar_fields(x):
    """Only inspect fields likely to be metadata; never inspect action array values."""
    objs = [x]
    if isinstance(x, dict):
        for k in ('metadata', 'meta', 'config', 'trial', 'evaluation'):
            if isinstance(x.get(k), dict):
                objs.append(x[k])
    result = {}
    for o in objs:
        if isinstance(o, dict):
            for k in ('suite', 'task_id', 'model', 'model_name', 'policy', 'policy_name', 'seed', 'random_seed', 'task_seed', 'success', 'task_success'):
                v = o.get(k)
                if isinstance(v, (str, int, float, bool)) and k not in result:
                    result[k] = v
    return result


def inspect_structured(path: Path):
    record = {'inspection': 'not_decoded', 'field_paths_sample': [], 'field_presence': {}, 'metadata_scalars': {}}
    if path.suffix.lower() not in {'.json', '.jsonl'}:
        record['inspection'] = 'metadata_only_unsupported_format'
        return record
    if path.stat().st_size > LIMIT_JSON_BYTES:
        record['inspection'] = 'skipped_over_size_limit'
        return record
    try:
        if path.suffix.lower() == '.json':
            with path.open('r', encoding='utf-8') as f:
                data = json.load(f)
        else:
            with path.open('r', encoding='utf-8') as f:
                sample = [json.loads(line) for _, line in zip(range(3), (ln for ln in f if ln.strip()))]
            data = {'sampled_lines': sample}
        paths = field_paths(data)
        record['inspection'] = 'bounded_schema_only'
        record['field_paths_sample'] = [p for _, p in paths[:40]]
        record['field_presence'] = {
            'action_named_fields': [p for k, p in paths if k in ACTION_KEYS][:12],
            'observation_named_fields': [p for k, p in paths if k in OBS_KEYS][:12],
            'seed_named_fields': [p for k, p in paths if k in SEED_KEYS][:12],
            'success_named_fields': [p for k, p in paths if k in SUCCESS_KEYS][:12],
        }
        root = data
        if isinstance(root, list) and root:
            root = root[0]
        if path.suffix.lower() == '.jsonl' and isinstance(data.get('sampled_lines'), list) and data['sampled_lines']:
            root = data['sampled_lines'][0]
        record['metadata_scalars'] = scalar_fields(root)
        record['root_type'] = type(data).__name__
        if isinstance(data, list):
            record['root_list_length'] = len(data)
    except (OSError, UnicodeError, ValueError, json.JSONDecodeError) as e:
        record['inspection'] = 'parse_failed'
        record['error_type'] = type(e).__name__
    return record


def file_iter(root: Path):
    count = 0
    for parent, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in {'.git', '__pycache__', 'classification_feasibility'})
        for filename in sorted(files):
            count += 1
            if count > LIMIT_FILES:
                raise RuntimeError('SCAN_LIMIT_EXCEEDED')
            path = Path(parent) / filename
            if path.is_symlink() or not path.is_file():
                continue
            yield path


def scan(repo: Path):
    audit = repo / AUDIT_REL
    results = repo / RESULTS_REL
    if not audit.is_file():
        raise FileNotFoundError(f'PRIOR_AUDIT_NOT_FOUND: {audit}')
    actual_sha = sha256(audit)
    if actual_sha != AUDIT_SHA256:
        raise ValueError(f'PRIOR_AUDIT_SHA256_MISMATCH: {actual_sha}')
    with audit.open('r', encoding='utf-8') as f:
        json.load(f)  # Validate JSON; schema-independent on purpose.
    if not results.is_dir():
        raise FileNotFoundError(f'RESULTS_NOT_FOUND: {results}')

    entries = []
    unmatched_scanned = 0
    for path in file_iter(results):
        ext = path.suffix.lower()
        if ext not in IMAGES | STRUCTURED:
            continue
        rel = path.relative_to(results).as_posix()
        targets = matched_targets(rel)
        if not targets:
            unmatched_scanned += 1
            continue
        entry = {
            'relative_path': (RESULTS_REL / rel).as_posix(),
            'candidate_task_links': [{'suite': s, 'task_id': i} for s, i in targets],
            'binding_basis': 'filename_or_directory_alias_only',
            'kind': 'image_metadata_only' if ext in IMAGES else 'structured_file',
            'size_bytes': path.stat().st_size,
            'model_from_path': model_from_text(rel),
        }
        if ext in STRUCTURED:
            entry.update(inspect_structured(path))
            meta = entry.get('metadata_scalars') or {}
            entry['model_from_metadata'] = model_from_text(str(meta.get('model', '')) + ' ' + str(meta.get('model_name', '')) + ' ' + str(meta.get('policy', '')) + ' ' + str(meta.get('policy_name', '')))
            if 'task_id' in meta and 'suite' in meta:
                try:
                    parsed = (str(meta['suite']), int(meta['task_id']))
                    entry['metadata_task_consistent'] = parsed in targets
                except (ValueError, TypeError):
                    entry['metadata_task_consistent'] = False
            else:
                entry['metadata_task_consistent'] = None
        entries.append(entry)

    by_task = []
    for suite, task_id, _ in TARGETS:
        matching = [e for e in entries if {'suite': suite, 'task_id': task_id} in e['candidate_task_links']]
        models = collections.Counter()
        by_kind = collections.Counter()
        feature_counts = collections.Counter()
        metadata_verified = 0
        conflicts = 0
        for e in matching:
            by_kind[e['kind']] += 1
            model = e.get('model_from_metadata') or e.get('model_from_path') or ['UNKNOWN']
            if len(model) != 1:
                models['AMBIGUOUS'] += 1
            else:
                models[model[0]] += 1
            if e.get('metadata_task_consistent') is True:
                metadata_verified += 1
            if e.get('metadata_task_consistent') is False:
                conflicts += 1
            for k, v in e.get('field_presence', {}).items():
                if v:
                    feature_counts[k] += 1
        by_task.append({
            'suite': suite, 'task_id': task_id, 'candidate_files': len(matching),
            'models': dict(models), 'kinds': dict(by_kind),
            'named_field_presence_counts': dict(feature_counts),
            'metadata_task_consistent_files': metadata_verified,
            'metadata_task_conflicts': conflicts,
        })
    output = {
        'stage': 'step33_4d_existing_record_schema_inventory_only',
        'source_audit_sha256': actual_sha,
        'rules_version': 'v1.0 unchanged',
        'scope': str(RESULTS_REL),
        'scope_note': 'Filtered path-alias subset of filesystem; not directly comparable to the 256-entry step33-4c audit.',
        'candidate_files': len(entries),
        'unmatched_files_in_scanned_scope': unmatched_scanned,
        'tasks': by_task,
        'files': entries,
        'limits': {'max_json_bytes': LIMIT_JSON_BYTES, 'max_files_visited': LIMIT_FILES, 'schema_depth': 5},
        'interpretation_limit': 'Presence of keys is not proof of usable action traces, visual observability, information necessity, or cross-model comparability. No image pixels examined.',
        'A_to_D_status': 'NOT_ASSESSED',
    }
    return output


def markdown(data):
    lines = [
        '# Step 33-4d: existing log schema/readiness inventory', '',
        '- Stage: read-only source inspection; no VLA or LIBERO runs.',
        f"- Prior audit SHA256: `{data['source_audit_sha256']}`",
        f"- Candidate files examined: {data['candidate_files']}",
        f"- A-D judgment: {data['A_to_D_status']}",
        '- Path matches remain provisional unless metadata independently confirms them.',
        '- Field names indicate only possible data availability, NOT demonstrated usable traces.',
        '', '## Per-task summary', '',
        '| Suite / task | Candidate files | Model indications | File kinds | Action-key files | Observation-key files | Seed-key files | Success-key files | Metadata consistent | Conflicts |',
        '|---|---:|---|---|---:|---:|---:|---:|---:|---:|'
    ]
    for t in data['tasks']:
        f = t['named_field_presence_counts']
        lines.append('| {suite} / {task_id} | {candidate_files} | {models} | {kinds} | {actions} | {obs} | {seed} | {success} | {verified} | {conflicts} |'.format(
            **t, actions=f.get('action_named_fields', 0), obs=f.get('observation_named_fields', 0),
            seed=f.get('seed_named_fields', 0), success=f.get('success_named_fields', 0),
            verified=t['metadata_task_consistent_files'], conflicts=t['metadata_task_conflicts']))
    lines += ['', '## Structured file samples (bounded schema)', '']
    for t in data['tasks']:
        ident = {'suite': t['suite'], 'task_id': t['task_id']}
        entries = [e for e in data['files'] if ident in e['candidate_task_links'] and e['kind'] == 'structured_file']
        lines += [f"### {t['suite']} / {t['task_id']} ({len(entries)} structured candidates)"]
        for e in entries[:8]:
            f = e.get('field_presence', {})
            lines.append(f"- `{e['relative_path']}`; inspection={e.get('inspection', 'n/a')}; fields={', '.join(k for k, v in f.items() if v) or 'none found'}; metadata={e.get('metadata_scalars', {})}")
        if len(entries) > 8:
            lines.append(f'- {len(entries)-8} further files listed in JSON.')
        lines.append('')
    lines += [
        '## Interpretation / stop conditions', '',
        '- Do not treat a path alias as a verified task link.',
        '- Do not infer that an action-key represents a valid per-step executed trajectory.',
        '- Do not infer images are visually ambiguous or that external information is necessary.',
        '- Do not assign A-D grades or compare VLA abilities in this step.',
        '- Stop after report generation; no experiments, replay, prompt/task editing, training, commit or push.',
    ]
    return '\n'.join(lines) + '\n'


def create_new(path: Path, contents: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(contents)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path.cwd())
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--output-json', type=Path, default=DEFAULT_JSON)
    p.add_argument('--output-md', type=Path, default=DEFAULT_MD)
    args = p.parse_args()
    repo = args.repo.expanduser().resolve()
    out_json = args.output_json if args.output_json.is_absolute() else repo / args.output_json
    out_md = args.output_md if args.output_md.is_absolute() else repo / args.output_md
    for path in (out_json, out_md):
        if path.exists():
            raise SystemExit(f'OUTPUT_ALREADY_EXISTS_STOP: {path}')
    if out_json == out_md:
        raise SystemExit('OUTPUT_PATHS_NOT_DISTINCT_STOP')
    result = scan(repo)
    print(f"STEP33_4D_AUDIT_SHA256: {result['source_audit_sha256']}")
    print(f"STEP33_4D_CANDIDATE_FILES: {result['candidate_files']}")
    print('STEP33_4D_TASK_SUMMARY:')
    for t in result['tasks']:
        print(json.dumps(t, ensure_ascii=False, sort_keys=True))
    print(f"STEP33_4D_AD_STATUS: {result['A_to_D_status']}")
    if args.dry_run:
        print('STEP33_4D_DRY_RUN_OK')
        return
    j = (json.dumps(result, ensure_ascii=False, indent=2) + '\n').encode('utf-8')
    m = markdown(result).encode('utf-8')
    create_new(out_json, j)
    create_new(out_md, m)
    print(f'STEP33_4D_OUTPUT_JSON: {out_json}')
    print(f'STEP33_4D_OUTPUT_MD: {out_md}')
    print('STEP33_4D_SCHEMA_AUDIT_COMPLETE')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print(f'STEP33_4D_STOP: {exc}', file=sys.stderr)
        raise SystemExit(1)
