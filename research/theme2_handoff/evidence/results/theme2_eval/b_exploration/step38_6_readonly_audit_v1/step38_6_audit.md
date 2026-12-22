# Step 38-6 Task 7 B exploration read-only audit

Read-only. Scope: Task 7, this B_INFO condition, exploration only.

| model | cond | steps | success | max_q | q_before_last | q_after_last | q_terminal | on_crossing | terminal_class | last_after_class |
|---|---|---:|---|---:|---:|---:|---:|---|---|---|
| pi05 | B_INFO | 80 | True | 0.4784245327827806 | 0.4784245327827806 | 0.0 | None | unevaluable_success_but_crossing_not_in_recorded_series_final_transition_or_reset | terminal_qpos_not_recorded | last_state_after_near_initial_after_rise_consistent_with_post_reset |
| pi05 | BASE | 80 | True | 0.4793261423421024 | 0.4793261423421024 | 0.0 | None | unevaluable_success_but_crossing_not_in_recorded_series_final_transition_or_reset | terminal_qpos_not_recorded | last_state_after_near_initial_after_rise_consistent_with_post_reset |
| smolvla | B_INFO | 300 | False | 0.0 | 0.0 | 0.0 | None | not_reached_in_recorded_series | terminal_qpos_not_recorded | last_state_after_no_reset_signature |
| smolvla | BASE | 71 | True | 0.5131133589957769 | 0.48166030411489935 | 0.5131133589957769 | None | observed_only_in_state_after_series | terminal_qpos_not_recorded | last_state_after_on_range_consistent_with_pre_reset |
| xvla | B_INFO | 83 | True | 0.46947759414220236 | 0.46947759414220236 | 0.0 | None | unevaluable_success_but_crossing_not_in_recorded_series_final_transition_or_reset | terminal_qpos_not_recorded | last_state_after_near_initial_after_rise_consistent_with_post_reset |
| xvla | BASE | 81 | True | 0.4887094970273388 | 0.4887094970273388 | 0.0 | None | unevaluable_success_but_crossing_not_in_recorded_series_final_transition_or_reset | terminal_qpos_not_recorded | last_state_after_near_initial_after_rise_consistent_with_post_reset |

SmolVLA B_INFO check: {"q_before_all_identical": true, "q_after_all_identical": true, "q_before_unique": 1, "max_recorded_qpos": 0.0, "success": false, "snapshot_movement": {"fields_range_gt_0.01": 6, "max_field_range": 0.2949697729215679}, "consistent_with_no_turnon": true}

Judgments:
- pi05 B_INFO success=True: on-crossing index unevaluable from records; do not infer; last state_after already post-reset signature; final transition qpos not recorded pre-reset
- pi05 BASE success=True: on-crossing index unevaluable from records; do not infer; last state_after already post-reset signature; final transition qpos not recorded pre-reset
- smolvla B_INFO success=False: no on-crossing in recorded series
- smolvla BASE success=True: on-crossing index interpretable from recorded series; last state_after qpos usable as pre-reset terminal value
- xvla B_INFO success=True: on-crossing index unevaluable from records; do not infer; last state_after already post-reset signature; final transition qpos not recorded pre-reset
- xvla BASE success=True: on-crossing index unevaluable from records; do not infer; last state_after already post-reset signature; final transition qpos not recorded pre-reset

Git before/after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []} / {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU MiB before/after: [15, 15] / [15, 15]
