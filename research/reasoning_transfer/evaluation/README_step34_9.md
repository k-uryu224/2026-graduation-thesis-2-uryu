# Step 34-9: blank human-assessment templates

`assessment_template.py` generates blank assessment records that a human
evaluator fills in later. It performs no automatic classification and no
automatic scoring.

## What is generated

- Input: validated episode bundles (`trial` / `calls` / `steps` /
  `outcome`), as JSON files holding one bundle object or a list.
- Output: a JSON list with **one blank assessment record per information
  proposition** in the input episodes. Each record references its
  proposition by `run_id` and a single-element `info_ids` list; the
  proposition text and its A–D / OUT / HOLD labels stay in the episode
  record and are neither copied into the template nor re-judged.
- `criterion_id` is supplied by the caller (`--criterion-id`) and recorded
  verbatim. This module invents no assessment criterion.
- All six schema items (`input_retention`, `behavior_response`,
  `semantic_alignment`, `execution_achievement`, `mechanism`,
  `basic_operation`) start as `not_assessed` with `evidence: []` and
  `rationale: null`, and `comparison_run_ids` starts empty. This holds
  regardless of whether the episode succeeded, failed, or ended without a
  success judgment; no status is inferred from the outcome.
- Every generated record passes the existing
  `validate("assessment", ...)` validator as-is. Episodes without
  information propositions contribute no templates.

## Filling in a template

The evaluator edits the generated JSON: set each item's `status`
(`pass` / `fail` / `unknown` / `not_assessed`), add `evidence` and
`rationale` (required by the validator for `pass` / `fail`), and fill
`comparison_run_ids` when a comparison is used. Records may be merged or
split by the evaluator if a criterion covers several propositions; the
generator does not decide that grouping. After filling, the file can be
passed to the step 34-6 aggregation CLI as `--assessments` input.
Unassessed items are counted as `not_assessed`, never as failures.

## CLI

```bash
python -m research.reasoning_transfer.evaluation.assessment_template \
  --episodes EPISODE_JSON [EPISODE_JSON ...] \
  --criterion-id CRITERION_ID \
  --output NEW_TEMPLATES_JSON
```

The output file must not already exist and its directory must exist;
existing files are never overwritten. Invalid episode input, a duplicate
`run_id`, or an invalid `criterion_id` stops generation with exit code 2
and creates no output file. No VLA inference, LIBERO execution, replay,
training or capability transfer is performed.
