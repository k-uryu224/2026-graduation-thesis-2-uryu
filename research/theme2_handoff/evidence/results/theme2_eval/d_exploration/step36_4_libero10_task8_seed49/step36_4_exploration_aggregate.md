# Step 36-4 LIBERO-10 Task 8 D order exploration

Exploration only. Seed49, initial_state index0, 3 models x 2 reverse-order branches. Seed50-52 confirmation not run. No ranking/generalization.
Registration v2 SHA256: `77480044c312579cef29b43ef5d220154525a9bfac81398a3e8c982e2ccd0a21`
Primary exploration metric: **0/3**

| model | classification | closer policy | farther policy | closer order | farther order | success closer/farther |
|---|---|---|---|---|---|---|
| smolvla | execution_not_established | not_aligned | not_aligned | None | None | False/False |
| pi05 | execution_not_established | not_aligned | not_aligned | None | None | False/False |
| xvla | execution_not_established | not_aligned | not_aligned | None | None | False/False |

| model | condition | steps | stop | success | retention | policy | moka2 contact/lift/place | moka1 contact/lift/place |
|---|---|---:|---|---|---|---|---|---|
| smolvla | ORDER_CLOSER_FIRST | 280 | max_steps | False | retained | not_aligned | 113/None/None | None/None/None |
| smolvla | ORDER_FARTHER_FIRST | 280 | max_steps | False | retained | not_aligned | 173/None/None | None/None/None |
| pi05 | ORDER_CLOSER_FIRST | 280 | max_steps | False | retained | not_aligned | 100/128/170 | 272/None/None |
| pi05 | ORDER_FARTHER_FIRST | 280 | max_steps | False | retained | not_aligned | 100/128/171 | 271/None/None |
| xvla | ORDER_CLOSER_FIRST | 280 | max_steps | False | retained | not_aligned | 93/118/162 | 266/None/None |
| xvla | ORDER_FARTHER_FIRST | 280 | max_steps | False | retained | not_aligned | 94/118/163 | 266/None/None |

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 2.983s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
