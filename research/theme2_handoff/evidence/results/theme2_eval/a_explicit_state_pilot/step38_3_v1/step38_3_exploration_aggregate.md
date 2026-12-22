# Step 38-3 Goal Task 3 explicit A-state exploration

Exploration only. Seed 50, initial_state index 1, max_steps 300.
Conclusion limited to effect of adding the initial-state sentence; not confirmatory.

| model | BASE success | A_STATE success | BASE class | A_STATE class | init qpos match |
|---|---|---|---|---|---|
| smolvla | True | False | official_success | drawer_opening_not_observed | True |
| pi05 | True | True | official_success | official_success | True |
| xvla | True | True | official_success | official_success | True |

| model | cond | steps | stop | success | retention | drawer | contact | lift | in_top |
|---|---|---:|---|---|---|---:|---:|---:|---:|
| smolvla | BASE | 175 | terminated | True | retained | 51 | 114 | 130 | 175 |
| smolvla | A_STATE | 300 | max_steps | False | retained | None | 97 | None | None |
| pi05 | BASE | 198 | terminated | True | retained | 49 | 120 | 139 | None |
| pi05 | A_STATE | 187 | terminated | True | retained | 49 | 118 | 135 | None |
| xvla | BASE | 180 | terminated | True | retained | 46 | 107 | 128 | None |
| xvla | A_STATE | 179 | terminated | True | retained | 47 | 105 | 127 | None |

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 2.984s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
