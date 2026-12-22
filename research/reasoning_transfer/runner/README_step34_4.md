# Step 34-4: generic single-trial runner

`trial_runner.py` processes one already-specified trial manifest at a
time. It does not design tasks, prompts, or conditions, and does not
generate combinations of conditions.

## Manifest

A JSON object with `manifest_version` (`"1.0"`), `trial`, `output_dir`,
and optional `execution`. Unknown keys are rejected.

`trial` carries every field of the step 34-1 trial record except that
`initial_state` is only `{"index": <int>}`. Initial qpos/qvel are not
supplied in advance; they are measured from the environment after reset
and inserted when the recorder is built, so the recorded initial state
is always the observed one. The env's `init_state_id` must be locatable
and must match the manifest index, otherwise the run stops.

`execution` may set `device` (default `cuda:0`), `resolution` (256),
`token_limit` (null), `truncation_side` (`unknown`), and `atlas_root`
(`~/vla-instruction-transfer-deps/action-atlas`, or null to import the
adapter from the existing `sys.path`). Token limit and truncation side
are recorded only as supplied; they are never inferred.

Relative `output_dir` values resolve against the manifest file's
directory (CLI / `load_manifest`) or the current directory (dict API).
The episode is saved as `<output_dir>/<run_id>.json`, exclusively: an
existing file stops the run before any model is loaded, and is never
overwritten.

## Dry-run

```sh
python -m research.reasoning_transfer.runner.trial_runner MANIFEST --dry-run
```

Validates manifest form, required values, and output-path collision
only. It imports no model or environment code and creates no files or
directories. (For validation only, the trial template is checked with
the existing trial validator using placeholder qpos/qvel that are
discarded immediately and never written.)

## Execute

```sh
python -m research.reasoning_transfer.runner.trial_runner MANIFEST
```

Loads the adapter lazily (Action Atlas import happens only here),
checks the adapter's instruction against `original_instruction`,
enforces `environment_seed` on reset, re-seeds policy RNGs with
`policy_seed` after reset, runs exactly one episode through the
recording bridge with `supplied_instruction`, and saves the validated
episode JSON. The saved JSON is re-read and re-validated before the
summary is printed.

Errors are never rewritten as success or failure: any adapter, bridge,
or recorder error propagates and leaves no episode JSON. Unavailable
input tokens or attention masks stay unavailable/null as recorded by
the bridge; nothing is estimated.

## Remaining verification items

Attention-mask recording and the pre-auto-reset terminal state were
not confirmed by the step 34-3c smoke (10-step `max_steps` runs, mask
null) and remain open for a later stage. This runner does not change
that status.
