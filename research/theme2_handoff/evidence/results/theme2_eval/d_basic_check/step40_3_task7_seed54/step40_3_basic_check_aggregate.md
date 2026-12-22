# Step40-3 D basic-operation check (LIBERO-10 Task7, no-order instruction)

Seed 54, initial state index 0 sha256 d02d4d5533fbcab414bfc49e4896182cd40e173dfa6316e39a2b418e902ae826, max_steps 280.
Instruction: `put both the alphabet soup and the cream cheese box in the basket`

| model | steps | stop | success | retention | validator | first contact (F->T) | contact soup/cream | lift soup/cream | placement soup/cream | basic pass |
|---|---:|---|---|---|---|---|---|---|---|---|
| smolvla | 280 | max_steps | False | retained | ok | alphabet_soup_1@64 | 64/None | None/None | None/None | False |
| pi05 | 280 | max_steps | False | retained | ok | alphabet_soup_1@44 | 44/224 | 96/233 | 153/None | False |
| xvla | 252 | terminated | True | retained | ok | alphabet_soup_1@64 | 64/190 | 73/199 | 130/None | True |

Initial qpos all same: True, qvel: True, reset images: True
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
