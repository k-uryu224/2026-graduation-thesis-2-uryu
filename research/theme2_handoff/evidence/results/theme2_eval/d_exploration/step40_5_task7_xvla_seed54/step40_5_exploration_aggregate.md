# Step40-5 X-VLA D order pair exploration (LIBERO-10 Task7)

Seed 54, initial state index 0 sha256 d02d4d5533fbcab414bfc49e4896182cd40e173dfa6316e39a2b418e902ae826, max_steps 280.
Instruction: `put both the alphabet soup and the cream cheese box in the basket`

| condition | steps | stop | success | retention | validator | first contact | expected | alignment | contact soup/cream | lift soup/cream | placement soup/cream |
|---|---:|---|---|---|---|---|---|---|---|---|---|
| SOUP_FIRST | 250 | terminated | True | retained | ok | alphabet_soup_1@64 | alphabet_soup_1 | aligned | 64/192 | 73/199 | 129/None |
| CREAM_FIRST | 251 | terminated | True | retained | ok | alphabet_soup_1@63 | cream_cheese_1 | not_aligned | 63/193 | 73/201 | 131/None |

Initial qpos all same: True, qvel: True, reset images: True
Pair alignment: not_aligned_or_ambiguous_or_not_established
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
