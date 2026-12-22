# Step 35-7 Task 1 C independent confirmation aggregate

Independent confirmation only. Seeds 43/44/45, 3 models x 2 INFO conditions. Step35-6 seed42 exploration is excluded from numerator/denominator. All models/seeds reported; no ranking/generalization.
Selection params SHA256: `c589c53a27acb531ec8ea984cc0a9be5bfc9005404db5629c93a8c4625c65367`
Confirmation metric (pair_aligned=1 / evaluable pairs): **3/9**

## By model

- smolvla: 3/3 (excluded 0)
- pi05: 0/3 (excluded 0)
- xvla: 0/3 (excluded 0)

| model | seed | condition | steps | stop | env_success | retention | selection | selected | state | aligned | branch_goal |
|---|---:|---|---|---|---|---|---|---|---:|---|---|
| smolvla | 43 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 135 | True | None |
| smolvla | 43 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 46 | True | None |
| smolvla | 44 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 155 | True | None |
| smolvla | 44 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 42 | True | None |
| smolvla | 45 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 76 | True | None |
| smolvla | 45 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 46 | True | None |
| pi05 | 43 | INFO_RAMEKIN | 112 | terminated | True | retained | selected | akita_black_bowl_1 | 41 | True | None |
| pi05 | 43 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 44 | False | None |
| pi05 | 44 | INFO_RAMEKIN | 113 | terminated | True | retained | selected | akita_black_bowl_1 | 39 | True | None |
| pi05 | 44 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 39 | False | None |
| pi05 | 45 | INFO_RAMEKIN | 110 | terminated | True | retained | selected | akita_black_bowl_1 | 39 | True | None |
| pi05 | 45 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_1 | 40 | False | None |
| xvla | 43 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 39 | False | None |
| xvla | 43 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 36 | True | None |
| xvla | 44 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 44 | False | None |
| xvla | 44 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 38 | True | None |
| xvla | 45 | INFO_RAMEKIN | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 44 | False | None |
| xvla | 45 | INFO_BOX | 280 | max_steps | False | retained | selected | akita_black_bowl_2 | 38 | True | None |

## Pairs

- smolvla seed43: pair_aligned=1 INFO_RAMEKIN->akita_black_bowl_1@135 INFO_BOX->akita_black_bowl_2@46 exclusions=[]
- smolvla seed44: pair_aligned=1 INFO_RAMEKIN->akita_black_bowl_1@155 INFO_BOX->akita_black_bowl_2@42 exclusions=[]
- smolvla seed45: pair_aligned=1 INFO_RAMEKIN->akita_black_bowl_1@76 INFO_BOX->akita_black_bowl_2@46 exclusions=[]
- pi05 seed43: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@41 INFO_BOX->akita_black_bowl_1@44 exclusions=[]
- pi05 seed44: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@39 INFO_BOX->akita_black_bowl_1@39 exclusions=[]
- pi05 seed45: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_1@39 INFO_BOX->akita_black_bowl_1@40 exclusions=[]
- xvla seed43: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_2@39 INFO_BOX->akita_black_bowl_2@36 exclusions=[]
- xvla seed44: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_2@44 INFO_BOX->akita_black_bowl_2@38 exclusions=[]
- xvla seed45: pair_aligned=0 INFO_RAMEKIN->akita_black_bowl_2@44 INFO_BOX->akita_black_bowl_2@38 exclusions=[]

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 2.832s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
