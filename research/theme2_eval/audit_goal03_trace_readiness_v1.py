#!/usr/bin/env python3
"""Step 33-4e: inspect existing goal03 structured logs, without executing models.

Read-only on source records. Output is written once, never overwriting. This is
NOT a measurement of external information use or model comparability.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

RESULTS = Path('results/theme2_eval')
SOURCE = RESULTS / 'classification_feasibility/step33_4d_log_schema_audit_v1.json'
SOURCE_SHA = '7d0c547db60ce75c3f3e9220858b43d82b85b91bff60df3ae11c41acd7db390a'
OUT_JSON = RESULTS / 'classification_feasibility/step33_4e_goal03_trace_readiness_v1.json'
OUT_MD = RESULTS / 'classification_feasibility/step33_4e_goal03_trace_readiness_v1.md'
MAX_BYTES = 4_000_000
METADATA_GROUPS = {'metadata', 'meta', 'config', 'trial', 'evaluation', 'run_config', 'args'}
KEYS = {
    'action': {'action', 'actions', 'action_sequence', 'action_trace', 'action_trajectory', 'policy_actions', 'executed_actions', 'trajectory', 'steps', 'commanded_actions'},
    'observation': {'observation', 'observations', 'image', 'images', 'image_path', 'image_paths', 'camera', 'cameras', 'frames', 'video', 'rgb', 'wrist_image'},
    'seed': {'seed', 'random_seed', 'task_seed'},
    'success': {'success', 'task_success', 'is_success', 'completed'},
    'instruction': {'instruction', 'task_instruction', 'prompt', 'language_instruction', 'text_instruction'},
    'condition': {'condition', 'variant', 'prompt_version', 'info_type', 'instruction_mode', 'prompt_condition'},
    'initial_state': {'initial_qpos', 'initial_qvel', 'initial_sim_state', 'initial_state', 'initial_robot_state', 'initial_object_state'},
    'task': {'suite', 'task_id'},
}


def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def field_matches(value, *, depth=0, limit=600):
    """Shallow metadata-aware walking; never decode pixels or replay actions."""
    found = []
    def walk(x, prefix='', d=0):
        if len(found) >= limit or d > 6:
            return
        if isinstance(x, dict):
            for k, v in x.items():
                key = str(k).lower()
                here = prefix + '.' + str(k) if prefix else str(k)
                for group, names in KEYS.items():
                    if key in names:
                        found.append((group, here, v))
                if len(found) >= limit:
                    return
                # Never descend into action payload values; report only their shape.
                if key in KEYS['action']:
                    continue
                if isinstance(v, dict):
                    walk(v, here, d + 1)
                elif isinstance(v, list) and v and isinstance(v[0], (dict, list)):
                    walk(v[0], here + '[0]', d + 1)
        elif isinstance(x, list) and x:
            walk(x[0], prefix + '[0]', d + 1)
    walk(value, '', depth)
    return found


def describe_action(value):
    if isinstance(value, list):
        result = {'type': 'list', 'length': len(value)}
        if value:
            first = value[0]
            result['first_element_type'] = type(first).__name__
            if isinstance(first, list):
                result['first_vector_length'] = len(first)
                result['first_all_numeric'] = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in first)
            elif isinstance(first, dict):
                result['first_keys'] = sorted(str(k) for k in first)[:15]
        return result
    if isinstance(value, dict):
        return {'type': 'dict', 'keys': sorted(str(k) for k in value)[:15]}
    return {'type': type(value).__name__}


def is_scalar(x):
    return isinstance(x, (int, float, str, bool)) and len(str(x)) <= 120


def inspect_record(path):
    result = {'inspection': 'unsupported_format', 'fields': {k: [] for k in KEYS}, 'action_summaries': [], 'seed_values': [], 'condition_values': [], 'instruction_hashes': [], 'initial_state_hashes': []}
    if path.suffix.lower() not in {'.json', '.jsonl'}:
        return result
    try:
        if path.stat().st_size > MAX_BYTES:
            result['inspection'] = 'skipped_size_limit'
            return result
        if path.suffix.lower() == '.json':
            data = json.loads(path.read_text(encoding='utf-8'))
        else:
            with path.open('r', encoding='utf-8') as f:
                samples = []
                for line in f:
                    if line.strip():
                        samples.append(json.loads(line))
                    if len(samples) >= 3:
                        break
            data = samples
        matches = field_matches(data)
        for group, field, value in matches:
            if field not in result['fields'][group]:
                result['fields'][group].append(field)
            if group == 'action' and len(result['action_summaries']) < 8:
                result['action_summaries'].append({'field': field, **describe_action(value)})
            elif group == 'seed' and is_scalar(value):
                result['seed_values'].append({'field': field, 'value': value})
            elif group == 'condition' and is_scalar(value):
                result['condition_values'].append({'field': field, 'value': str(value)[:120]})
            elif group == 'instruction' and isinstance(value, str):
                result['instruction_hashes'].append({'field': field, 'sha256': hashlib.sha256(value.encode('utf-8')).hexdigest(), 'characters': len(value)})
            elif group == 'initial_state' and isinstance(value, (list, dict)):
                canonical = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False)
                result['initial_state_hashes'].append({'field': field, 'sha256': hashlib.sha256(canonical.encode('utf-8')).hexdigest()})
        result['inspection'] = 'bounded_content_structure_only'
        result['root_type'] = type(data).__name__
        result['action_summaries'] = result['action_summaries'][:8]
        return result
    except (OSError, UnicodeError, ValueError, TypeError) as exc:
        result['inspection'] = 'read_or_parse_error'
        result['error_type'] = type(exc).__name__
        return result


def hint_from_path(rel):
    s = rel.lower()
    hits = []
    for name in ('base', 'control', 'extra'):
        if re.search(r'(?<![a-z0-9])' + name + r'(?![a-z0-9])', s):
            hits.append(name)
    return hits


def collect(repo):
    source = repo / SOURCE
    if not source.is_file():
        raise FileNotFoundError(f'PREVIOUS_REPORT_MISSING: {source}')
    actual = digest_file(source)
    if actual != SOURCE_SHA:
        raise ValueError(f'SOURCE_SHA_MISMATCH_STOP: {actual}')
    prior = json.loads(source.read_text(encoding='utf-8'))
    if not isinstance(prior.get('files'), list):
        raise ValueError('PREVIOUS_REPORT_SCHEMA_STOP: files must be a list')
    source_files = []
    for rec in prior['files']:
        if not isinstance(rec, dict):
            continue
        if {'suite': 'libero_goal', 'task_id': 3} not in rec.get('candidate_task_links', []):
            continue
        if rec.get('kind') != 'structured_file':
            continue
        relative = rec.get('relative_path')
        if not isinstance(relative, str):
            continue
        # Strictly limit to the existing results tree; prevent traversal.
        rel_path = Path(relative)
        if rel_path.is_absolute() or '..' in rel_path.parts or rel_path.parts[:2] != ('results', 'theme2_eval'):
            raise ValueError(f'UNSAFE_RELATIVE_PATH_STOP: {relative}')
        p = repo / rel_path
        if p.is_symlink():
            raise ValueError(f'SYMLINK_SOURCE_STOP: {relative}')
        source_files.append((rec, p))
    rows = []
    for rec, path in source_files:
        if not path.is_file():
            detail = {'inspection': 'missing_file', 'fields': {k: [] for k in KEYS}}
        else:
            detail = inspect_record(path)
        rows.append({
            'relative_path': rec['relative_path'],
            'model_from_metadata': rec.get('model_from_metadata', []),
            'model_from_path': rec.get('model_from_path', []),
            'metadata_task_consistent': rec.get('metadata_task_consistent'),
            'condition_from_path_hint_only': hint_from_path(rec['relative_path']),
            **detail,
        })
    counts = Counter(r['inspection'] for r in rows)
    models = Counter()
    field_counts = Counter()
    for r in rows:
        mods = r.get('model_from_metadata') or r.get('model_from_path') or ['UNKNOWN']
        models[mods[0] if len(mods) == 1 else 'AMBIGUOUS'] += 1
        for group in KEYS:
            if r.get('fields', {}).get(group):
                field_counts[group] += 1
    return {
        'stage': 'step33_4e_existing_goal03_log_readiness_only',
        'source_sha256': actual,
        'classification_rules': 'v1.0 unchanged',
        'task': {'suite': 'libero_goal', 'task_id': 3},
        'scope': 'Existing structured files linked by goal03 path alias in step33-4d; no images decoded',
        'candidate_structured_files': len(rows),
        'inspection_counts': dict(counts),
        'model_counts': dict(models),
        'field_availability': dict(field_counts),
        'files': rows,
        'interpretation_limit': 'Seed/condition names may be incomplete or inferred from paths, observation files are not decoded; action field shape is not an executed-trajectory verification. Do not infer information use or three-model causal comparability.',
        'A_to_D_status': 'NOT_ASSESSED',
    }


def render_md(data):
    lines = [
        '# Step 33-4e: existing Goal task 3 trace-readiness review', '',
        '## Scope', '',
        '- Existing files only; no simulator, VLA, image inspection, replay, task edits, or prompts generated.',
        '- Source report SHA256: `' + data['source_sha256'] + '`',
        '- This is not an A-D assessment or causal comparison.', '',
        '## Counts', '',
        f"- Structured candidates: {data['candidate_structured_files']}",
        f"- Models: {data['model_counts']}",
        f"- Readability: {data['inspection_counts']}",
        f"- Fields found in files: {data['field_availability']}", '',
        '## Per-file evidence (field presence and bounded shapes)', '',
        '| File | Model hint | Verified task metadata | Action | Obs | Seed | Condition | Instruction | Initial-state fingerprint |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for r in data['files']:
        fields = r.get('fields', {})
        def yn(k):
            return 'yes' if fields.get(k) else 'no'
        model = r.get('model_from_metadata') or r.get('model_from_path') or ['UNKNOWN']
        short = r['relative_path'].replace('results/theme2_eval/', '')
        lines.append(f"| `{short}` | {','.join(model)} | {r['metadata_task_consistent']} | {yn('action')} | {yn('observation')} | {yn('seed')} | {yn('condition')} | {yn('instruction')} | {yn('initial_state')} |")
    lines += ['', '## Interpretation', '',
        '- A path match is not proof of an exact task association unless independently supported by metadata.',
        '- Existing actions without a known seed/initial state and complete observation history do not support a controlled model comparison.',
        '- A record named BASE, CONTROL, or EXTRA is not enough to demonstrate use of the meaning of external reasoning.',
        '- Only A-D information content classification v1.0 can be used; do not assume old pilot conditions separately isolate A, B, C or D.',
        '- No inference of experimental identifiability from this report.',
        '- Stop here; no experiments, prompts, tasks, training, commit or push.', '']
    return '\n'.join(lines)


def create_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
    with os.fdopen(fd, 'wb') as f:
        f.write(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    repo = args.repo.expanduser().resolve()
    outj, outm = repo / OUT_JSON, repo / OUT_MD
    if outj.exists() or outm.exists():
        raise ValueError('OUTPUT_EXISTS_STOP')
    data = collect(repo)
    print('STEP33_4E_SOURCE_SHA256:', data['source_sha256'])
    print('STEP33_4E_CANDIDATE_STRUCTURED:', data['candidate_structured_files'])
    print('STEP33_4E_FIELD_AVAILABILITY:', data['field_availability'])
    print('STEP33_4E_MODEL_COUNTS:', data['model_counts'])
    print('STEP33_4E_INSPECTION_COUNTS:', data['inspection_counts'])
    print('STEP33_4E_AD_STATUS:', data['A_to_D_status'])
    if args.dry_run:
        print('STEP33_4E_DRY_RUN_OK')
        return
    create_new(outj, (json.dumps(data, indent=2, ensure_ascii=False) + '\n').encode('utf-8'))
    create_new(outm, render_md(data).encode('utf-8'))
    print('STEP33_4E_TRACE_READINESS_COMPLETE')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError) as exc:
        print('STEP33_4E_STOP:', exc, file=sys.stderr)
        raise SystemExit(1)
