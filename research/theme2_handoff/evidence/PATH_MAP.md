# pasaanaの絶対パス対応表

この表は、`evidence/results/theme2_eval/` にコピーした6件の事前登録JSONに現れる
`/home/k-uryu/` 始まりのパスを、元のバイト列を変えずに解釈するための記録である。
17箇所、15種類の文字列を確認した。実験やテストは実行していない。

- `ACTION_ATLAS_ROOT`（pasaana）: `/home/k-uryu/vla-instruction-transfer-deps/action-atlas`
- Action Atlas HEAD: `6025c47658d4f63891daf4be66757489db0e0949`（確認時の作業ツリーはclean）
- 同HEADが固定する `LIBERO` submodule gitlink/checkout: `8f1084e3132a39270c3a13ebe37270a43ece2a01`（確認時の作業ツリーはclean）
- `RUNTIME_LIBERO_ROOT`（pasaana）: `/home/k-uryu/micromamba/envs/actionatlas/lib/python3.12/site-packages/libero/libero`

## LIBEROファイル

「JSON内のパス」は `RUNTIME_LIBERO_ROOT/` 以降の部分であり、表中の `./` は元JSON中にある場合もある。
「Action Atlas内」は `ACTION_ATLAS_ROOT/` からの相対パス。SHA256は両方の実ファイルを個別に計算した。
一致行は上記submodule revisionのファイルと実行時版のバイト列が同じであることを確認済み。
この一致は実行環境の他の依存パッケージまで同一であることを意味しない。

| 参照元JSON | JSON内のパス（`RUNTIME_LIBERO_ROOT/` 以降） | Action Atlas内（`ACTION_ATLAS_ROOT/` 以降） | 実行時SHA256 | Action Atlas SHA256 | 対応 |
|---|---|---|---|---|---|
| A step38-3 | `./bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl` | `LIBERO/libero/libero/bddl_files/libero_goal/open_the_top_drawer_and_put_the_bowl_inside.bddl` | `3056e4dc72ee590432cfb18c610fd077a572c8b8f256e45328031005dd0b6757` | 同左 | 一致 |
| B step38-5 | `./bddl_files/libero_goal/turn_on_the_stove.bddl` | `LIBERO/libero/libero/bddl_files/libero_goal/turn_on_the_stove.bddl` | `cbd2a0514d53226c5d09e17af40b22935d4cb6ff8fdaff0d55f555de1adecc13` | 同左 | 一致 |
| B step38-5 | `envs/objects/articulated_objects.py` | `LIBERO/libero/libero/envs/objects/articulated_objects.py` | `23380534f6f4bd61902fa5bfbff21551f4faa51aae9570e18882fd5bd5d3ba0b` | `f5187b0381d69a2a8736c1dcb646e5fa7c138a42950f92e30c21c2efaed52faa` | **不一致・実行時版の由来revisionは未確認** |
| C step39-4 | `./bddl_files/libero_goal/put_the_wine_bottle_on_top_of_the_cabinet.bddl` | `LIBERO/libero/libero/bddl_files/libero_goal/put_the_wine_bottle_on_top_of_the_cabinet.bddl` | `2ef6f403a8451e216af44158c1a6c975cf8e5058ad02d78367ac0be443d096fe` | 同左 | 一致 |
| C step39-4 | `./bddl_files/libero_goal/put_the_bowl_on_top_of_the_cabinet.bddl` | `LIBERO/libero/libero/bddl_files/libero_goal/put_the_bowl_on_top_of_the_cabinet.bddl` | `2ffba859a154f50c3c99ffb3420743fa5aa65c70bf7d4cd26f5bc81d07be5713` | 同左 | 一致 |
| C step35-8 | `init_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.init` | `LIBERO/libero/libero/init_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.init` | `3f66ccb2c58a0f290baed02513fd106514723f5d509f51113fb05fc1821ca7c9` | 同左 | 一致 |
| C step35-8 | `init_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.pruned_init` | `LIBERO/libero/libero/init_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.pruned_init` | `9b6927b6ef03460ab055141e1a1154ad85e5e290058d8ed3a8a314aff911f864` | 同左 | 一致 |
| C step35-8（3箇所、うち1箇所は `./` 付き） | `bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl` | `LIBERO/libero/libero/bddl_files/libero_spatial/pick_up_the_black_bowl_next_to_the_ramekin_and_place_it_on_the_plate.bddl` | `53a7516571412a2f46a27cbf8482d3b76dbad4221858c8f6b565d506c274e61d` | 同左 | 一致 |
| D step40-5、step40-6 | `./bddl_files/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.bddl` | `LIBERO/libero/libero/bddl_files/libero_10/LIVING_ROOM_SCENE1_put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket.bddl` | `e27ab37f512fe42e35771d6130f531e6a9656929e7b4c60b348b81360cf5675d` | 同左 | 一致 |

### Bの不一致

`articulated_objects.py` は同じ相対パスにあるが、実行時版は
`get_assets_path()` を使い、Action Atlas内のsubmodule版は
`pathlib.Path(__file__)` からassetsの場所を組み立てる。
両者のSHA256が異なるため、実行時版にLIBERO submodule revision
`8f1084e3132a39270c3a13ebe37270a43ece2a01` を割り当てない。
実行時版の由来commit/revisionは**未確認**。この表は差異を記録するものであり、
別環境のファイルを自動的に置換する指示ではない。

## リポジトリ内の結果原本への参照

C step35-8の事前登録には、Action Atlas外の結果原本への絶対パスが5箇所ある。
下表は `/home/k-uryu/2026-graduation-thesis-2-uryu/` からの相対パス。
Action Atlas相対パスとAction Atlas revisionは**該当なし**。これらの原本は
Git管理外であり、今回のコピーにも含まない。別環境で必要なら原本を別途取得し、
SHA256で同一性を確認する。

| リポジトリ相対パス | 原本SHA256 |
|---|---|
| `results/theme2_eval/c_candidate_screen/step35_5_v1/step35_5_candidate_screen.json` | `1713d9fe7715d2c36fbf62aaaab6a5542b40af33e6b7cfee95c416d406581805` |
| `results/theme2_eval/c_pilot_run/step35_6_spatial1_exploration_seed42/step35_6_preregistration.json` | `687d12c5bf799a7d2787f722b6cbe1b5d1ed2bc08d7445fb9d1c03c72c103fbe` |
| `results/theme2_eval/c_pilot_run/step35_6_spatial1_exploration_seed42/step35_6_execution_manifest.json` | `f27e42399751d9f0e54b984c19506c14e06935120b9bd69d6eb017dc0490a122` |
| `results/theme2_eval/c_pilot_run/step35_7_spatial1_confirmation_seed43_45/step35_7_preregistration.json` | `e3e531edfe71ee14a6b3912c88c5e6f8c4b7fa26de3a6417040749e37210aa08` |
| `results/theme2_eval/c_pilot_run/step35_7_spatial1_confirmation_seed43_45/step35_7_execution_manifest.json` | `e7ea5730d7012c9ab71239a3362308b0195566a29fb496aca1dcdc73cddb129e` |
