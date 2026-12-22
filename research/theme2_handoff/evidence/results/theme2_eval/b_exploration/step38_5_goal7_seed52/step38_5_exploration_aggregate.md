# Step 38-5 Goal Task 7 B-information exploration

Exploration only. Seed 52, initial_state index 0, max_steps 300.
B sentence: `Knob range: -0.005 to 2.1 radians. On: 0.5 to 2.1. Off: below 0.`

| model | cond | steps | stop | success | retention | on_idx | on_status | cum_rad | reversals | max_q | final_q |
|---|---|---:|---|---|---|---:|---|---:|---:|---:|---:|
| smolvla | BASE | 71 | terminated | True | retained | 71 | observed_in_recorded_series | 0.524609 | 1 | 0.5131133589957769 | 0.5131133589957769 |
| smolvla | B_INFO | 300 | max_steps | False | retained | None | not_reached | 0.0 | 0 | 0.0 | 0.0 |
| pi05 | BASE | 80 | terminated | True | retained | None | unevaluable_success_but_on_crossing_not_in_recorded_series | 0.491421 | 1 | 0.4793261423421024 | 0.4793261423421024 |
| pi05 | B_INFO | 80 | terminated | True | retained | None | unevaluable_success_but_on_crossing_not_in_recorded_series | 0.491422 | 1 | 0.4784245327827806 | 0.4784245327827806 |
| xvla | BASE | 81 | terminated | True | retained | None | unevaluable_success_but_on_crossing_not_in_recorded_series | 0.500515 | 1 | 0.4887094970273388 | 0.4887094970273388 |
| xvla | B_INFO | 83 | terminated | True | retained | None | unevaluable_success_but_on_crossing_not_in_recorded_series | 0.480875 | 1 | 0.46947759414220236 | 0.46947759414220236 |

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 2.868s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
