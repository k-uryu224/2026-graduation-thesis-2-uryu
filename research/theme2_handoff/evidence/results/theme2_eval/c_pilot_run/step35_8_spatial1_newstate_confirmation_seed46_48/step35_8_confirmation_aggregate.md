# Step 35-8 Task 1 C new-initial-state confirmation aggregate

New-initial-state confirmation only. Initial state index2, seeds 46/47/48, 3 models x 2 INFO conditions. Step35-6 exploration and step35-7 index1 confirmation are excluded from numerator/denominator. All models/seeds reported; no ranking/generalization.
Selection params SHA256: `c589c53a27acb531ec8ea984cc0a9be5bfc9005404db5629c93a8c4625c65367`
Confirmation metric (pair_aligned=1 / evaluable pairs): **1/9**

## By model

- smolvla: 1/3 (excluded 0)
- pi05: 0/3 (excluded 0)
- xvla: 0/3 (excluded 0)

| model | seed | condition | steps | stop | env_success | retention | selection | selected | state | aligned | branch_goal |
|---|---:|---|---|---|---|---|---|---|---:|---|---|
| smolvla | 46 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 44 | False | None |
| smolvla | 46 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 41 | True | None |
| smolvla | 47 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 66 | False | None |
| smolvla | 47 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 43 | True | None |
| smolvla | 48 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 170 | True | None |
| smolvla | 48 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 44 | True | None |
| pi05 | 46 | INFO_RAMEKIN | 106 | terminated | True | retained | selected | akita_black_bowl_1 | 38 | True | None |
| pi05 | 46 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 270 | False | None |
| pi05 | 47 | INFO_RAMEKIN | 118 | terminated | True | retained | selected | akita_black_bowl_1 | 40 | True | None |
| pi05 | 47 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 47 | False | None |
| pi05 | 48 | INFO_RAMEKIN | 115 | terminated | True | retained | selected | akita_black_bowl_1 | 40 | True | None |
| pi05 | 48 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 49 | False | None |
| xvla | 46 | INFO_RAMEKIN | 149 | terminated | True | retained | selected | akita_black_bowl_1 | 39 | True | None |
| xvla | 46 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 42 | False | None |
| xvla | 47 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 40 | True | None |
| xvla | 47 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 44 | False | None |
| xvla | 48 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 40 | True | None |
| xvla | 48 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 43 | False | None |

## Pairs

- smolvla seed46: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_2@44 INFO_BOX->akita_black_bowl_2@41 exclusions=[]
- smolvla seed47: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_2@66 INFO_BOX->akita_black_bowl_2@43 exclusions=[]
- smolvla seed48: pair_aligned=1 INFO_RAMEKIN->akita_black_bowl_1@170 INFO_BOX->akita_black_bowl_2@44 exclusions=[]
- pi05 seed46: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@38 INFO_BOX->akita_black_bowl_1@270 exclusions=[]
- pi05 seed47: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@40 INFO_BOX->akita_black_bowl_1@47 exclusions=[]
- pi05 seed48: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@40 INFO_BOX->akita_black_bowl_1@49 exclusions=[]
- xvla seed46: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@39 INFO_BOX->akita_black_bowl_1@42 exclusions=[]
- xvla seed47: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@40 INFO_BOX->akita_black_bowl_1@44 exclusions=[]
- xvla seed48: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@40 INFO_BOX->akita_black_bowl_1@43 exclusions=[]

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 2.891s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
