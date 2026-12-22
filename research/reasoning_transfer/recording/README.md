# Recording namespace
Future recorder must capture actual model input, observation references, native outputs,
environment action, and state after step BEFORE auto-reset. Stage 34-1 defines contracts only.

## Environment-step snapshots and events (`env_events.py`)

Each recorded state (`state_before` / `state_after`) may carry an optional
`env_snapshot` (`env_snapshot/1`): BDDL entity identifiers and positions
(objects, fixtures, sites), EEF position, gripper qpos, gripper-object /
object-object / object-fixture / object-site contacts, and contain/ontop
relations. The field is optional in `schemas/step.schema.json`, so records
written before this addition still validate unchanged. Values that cannot
be obtained are `null` with `unavailable`/`partial` status, never guessed.

Snapshots are environment-step states, not policy calls. Reset settling
steps are counted and excluded (`excluded_settling_steps` on the initial
snapshot); the reset-completed state is `phase="initial"`, and the state
captured at the inner physics step before auto-reset is
`phase="terminal_pre_reset"`.

`detect_events(series, EventParams(...))` applies one model-independent
rule (approach, gripper contact, grasp attempt, lift, release, placement)
to the common snapshot series from any of SmolVLA / pi0.5 / X-VLA.
Thresholds and ambiguous margins have no defaults: they must be fixed in
full before looking at results, and the parameter SHA-256 is returned with
the events. Missing inputs yield `unevaluable`, not `not_detected`.
