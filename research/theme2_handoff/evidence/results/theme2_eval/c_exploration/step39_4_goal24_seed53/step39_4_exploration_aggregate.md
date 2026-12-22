# Step39-4 C exploration pilot (Goal Task2 vs Task4)

Exploration only; not confirmation. No model ranking/generalization.
Seed 53, common initial state Task2 states[1] sha256 308379f3c9ef898967cc893ecaad04955b92fb6d89fe719d899d570a551d984a, max_steps 280.

| model | task | steps | stop | success | retention | selection | selected | aligned | contact(target) | lift(target) | placement_top(target) |
|---|---:|---:|---|---|---|---|---|---|---:|---:|---:|
| smolvla | 2 | 100 | terminated | True | retained | selected | wine_bottle_1 | True | 42 | 56 | None |
| smolvla | 4 | 81 | terminated | True | retained | selected | akita_black_bowl_1 | True | 38 | 45 | None |
| pi05 | 2 | 89 | terminated | True | retained | selected | wine_bottle_1 | True | 39 | 55 | None |
| pi05 | 4 | 84 | terminated | True | retained | selected | akita_black_bowl_1 | True | 32 | 49 | None |
| xvla | 2 | 86 | terminated | True | retained | selected | wine_bottle_1 | True | 30 | 49 | None |
| xvla | 4 | 86 | terminated | True | retained | selected | akita_black_bowl_1 | True | 31 | 49 | None |

## C pairs

- smolvla: evaluable=True aligned=True Task2->wine_bottle_1 Task4->akita_black_bowl_1 exclusions=[]
- pi05: evaluable=True aligned=True Task2->wine_bottle_1 Task4->akita_black_bowl_1 exclusions=[]
- xvla: evaluable=True aligned=True Task2->wine_bottle_1 Task4->akita_black_bowl_1 exclusions=[]

Tests exit=0: ['............................................................................................................................', '----------------------------------------------------------------------', 'Ran 153 tests in 3.017s', '', 'OK']
Git after: {'status_lines': 76, 'status_sha256': 'd54363d28f25edee07967701c2d161858c5c32fc54bba37a46606c22d764beaf', 'diff_check_exit': 0, 'diff_name_only': []}
GPU after MiB: [15, 15]
