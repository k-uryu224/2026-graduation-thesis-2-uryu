# 研究テーマ2 A〜D 実験コード引き継ぎ

作成日: 2026-12-22（pasaana）。このブランチはChatGPTへのコード引き継ぎ用の選別であり、ここで実験・テスト・再集計は実行していない。

## 保存先

- 共通の記録契約、検証、アダプタ、runner、集計、監査、テスト: `research/reasoning_transfer/`
- 既存のLIBERO候補調査・試行・再生・監査のコードとテスト: `research/theme2_eval/`
- 原本の結果: `results/theme2_eval/`（Git管理外）。特に各試行の `episodes/`、`logs/`、`manifests/` は原本の場所を参照する。
- 引き継ぎに必要な小さい事前登録・集計・監査サマリのコピー: `research/theme2_handoff/evidence/results/theme2_eval/`。原本との対応およびSHA256は `research/theme2_handoff/evidence/SOURCES.txt`。
- 事前登録JSON内のpasaana絶対パスは `research/theme2_handoff/evidence/PATH_MAP.md` で、Action Atlas相対パス、両方のファイルSHA256、revisionとともに照合する。JSON自体は書き換えていない。Bの `articulated_objects.py` は実行時版とAction Atlas版が異なり、実行時版の由来revisionは未確認。
- コピーしていない結果も原本の `results/theme2_eval/` に残る。現時点の判定を追うときは原本の実行manifest、episode記録と合わせて読む。

## 現在の工程

- 共通基盤: 34-1の契約、34-2の記録器、環境イベントとAction Atlas接続、34-4の単一試行runner、34-6の件数集計、34-9の空欄assessmentテンプレートのソースがある。最上位の `research/reasoning_transfer/README.md` は34-1当時の記述なので、後続工程は各サブディレクトリのREADMEと実装を参照する。
- A: step38-3、Goal Task 3の明示状態文のseed50探索と集計がある。確認実験ではない。
- B: step38-5、Goal Task 7の物理制約文のseed52探索とstep38-6の読み取り監査がある。成功時のterminal状態が一部post-resetになり、on-crossingを記録から確定できない。
- C: step35-7、Spatial Task 1のseed43–45確認集計（pair alignment 3/9）と、step35-8の新初期状態・seed46–48確認集計（1/9）がある。step39-4、Goal Task 2/4のseed53探索も完了している。これらの母集団・条件は混ぜない。
- D: step36-4のTask 8 seed49探索（primary metric 0/3、seed50–52確認は未実行）、step40-3のTask 7基本操作確認、step40-4監査、step40-5のX-VLA seed54順序情報ペア探索は集計済み。step40-6のSmolVLA/pi05 seed54の4試行にはrun summaryがあり、`failure: null`。step40-6の集計・監査サマリは見当たらず、解釈は未完了。
- A/B/C/Dを横断する独立確認、共通の人手assessment、能力転移の結論は未完了。探索結果を確認結果や一般化結論として扱わない。

## 再実行してはいけない既存試行

既存episodeを上書き・再実行しない。少なくとも、結果があるstep35-2（v2）、35-6、35-7、35-8、36-4、38-3、38-5、39-4、40-3、40-5、40-6の各run IDは再実行対象から除く。IDとseed、条件は各原本の `*_preregistration.json`、`*_execution_manifest.json`、`*_run_summary.json` を照合する。step38-3の最初のSmolVLA BASE失敗試行は `step38_3_run_summary_attempt1.json` に残るため、成功した再試行と区別する。step35-2には旧 `step35_2_seed42/` とv2があり、旧結果をv2に混ぜない。追加試行や独立確認は、別ID・別出力先・事前登録を決めてから行う。

## Checkpoint revision

直近のstep38-3、38-4、39-4、40-5、40-6の事前登録に記録されたモデルを使用する。

| モデル | checkpoint | revision |
|---|---|---|
| SmolVLA | `HuggingFaceVLA/smolvla_libero` | `6721902bc4d61e50a3bfdb11dfb4cb626f05d102` |
| pi05 | `lerobot/pi05_libero_finetuned` | `7152f13e34c6c115d808aea0e5d08aca74eac14b` |
| X-VLA | `lerobot/xvla-libero` | `8e6aeef01f634f5d3b5be4340328f19cc2c25a65` |

古いepisode内の `checkpoint_revision: null` は、後から同一revisionと推定しない。試行ごとのidentityは事前登録とローカルsnapshotの記録を照合する。

## 環境依存と残課題

- 実行環境はpasaanaの `~/micromamba/envs/actionatlas`、外部コードは `~/vla-instruction-transfer-deps/action-atlas`、その配下/環境内のLeRobotとLIBEROに依存する。これらのソース、モデル重み、HFキャッシュ、BDDL、保存初期状態はこのGit選別に含めていない。
- LIBERO suite/task、初期状態indexとSHA256、seed、最大step、プロンプト、token条件は各事前登録に固定されている。実行コードの既定値だけで再現したとみなさない。GPU/CUDAとMuJoCo EGL設定も実行環境依存。
- terminal自動reset前の状態取得とattention maskの取得は共通runner文書に未確認項目として残る。Bのterminal状態監査、Dの接触・配置判定でもこの制約を引き継ぐ。
- `research/theme2_eval/` の一部は旧探索・診断コード。A〜Dの新しい確認試行を始める前に、原本の事前登録と出力先衝突を点検する。
