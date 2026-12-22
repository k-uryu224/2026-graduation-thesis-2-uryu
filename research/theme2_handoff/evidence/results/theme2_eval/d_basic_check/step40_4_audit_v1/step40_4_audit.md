# Step40-4 Task7 basic-check read-only audit

Source: `results/theme2_eval/d_basic_check/step40_3_task7_seed54`

Initial vector SHA256 (prereg/env_recheck): d02d4d5533fbcab414bfc49e4896182cd40e173dfa6316e39a2b418e902ae826 / d02d4d5533fbcab414bfc49e4896182cd40e173dfa6316e39a2b418e902ae826

| model | success | steps | stop | validator | qpos maxdiff vs env_recheck | qvel maxdiff | contact F->T soup/cream | lift soup/cream | placement soup/cream | reset_count |
|---|---:|---:|---|---|---:|---:|---|---|---|---:|
| smolvla | False | 280 | max_steps | ok | 0.04847400718272432 | 0.05186839177031165 | 64/None | None/None | None/None | 1 |
| pi05 | False | 280 | max_steps | ok | 0.04847400718272432 | 0.05186839177031165 | 44/224 | 96/233 | 153/None | 1 |
| xvla | True | 252 | terminated | ok | 0.04847400718272432 | 0.05186839177031165 | 64/190 | 73/199 | 130/None | 2 |

Git status lines: 76, diff-check exit: 0
GPU: 0, 15, 49140
1, 15, 49140

Audit JSON SHA256: 3307a85b61ccba5db29f863e0033a8817ffb22e3bfe2e64c7df3b85485f44187
