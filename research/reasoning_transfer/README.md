# 研究テーマ2：reasoning_transfer / 工程34-1

## 今回の目的
既存の研究リポジトリに独立モジュールを新設するための共通記録仕様と
その検証器を作成する。LIBERO、LeRobot、Action Atlasを作り直さない。
旧 research/theme2_eval/ と既存結果は変更しない。
本工程はデータ契約のみ。実際の記録器・モデルアダプタ接続・試行実行・
指標計算は未実装。A〜Dの実証的妥当性も未確定。

## 分類規則（v1.0を維持）
出典：固定版 theme2_external_reasoning_classification_rules_v1.md
（Library ID libfile_8075f1ac420c8191b960b5259499030c）。
以下は実装のための要約であり、原規則の改訂ではない。

| ID | 内容 | 境界 |
|---|---|---|
| A | 状態・関係情報 | 現在・過去の状態、配置、関係、状態の推定 |
| B | 物理的制約・アフォーダンス情報 | 物理的成立条件、実行可能性、物理的帰結 |
| C | 目標・操作対象の特定情報 | 曖昧な目標・参照対象の解決結果。元の明示指示そのものは除く |
| D | 操作計画・行動方針情報 | 確定した目標への操作方法、順序、経路、方向、位置 |
| OUT / HOLD | 対象外 / 判定保留 | A〜Dに含めない、他ラベルと同一命題で併記しない |

意味上の命題単位で情報を登録し、分離できない場合に複数ラベルを許す。
由来（observation / external_reasoning / direct_instruction / unknown）、
生成元、形式、真偽、信頼度、行動への反映先を別フィールドにする。
分類を自動決定しない。external_reasoning には由来を説明する参照が必要。
参照の存在は内容の正しさや実際の推論生成を証明しない。
社会規範だけの判断は対象外、信頼度は別属性。
文献25事例の一致結果は分類判定の限定的な確認であり、基準⑤⑥は未達。

## ディレクトリ
- schemas/：JSON Schema Draft 2020-12、5種類の記録契約
- validation.py：標準ライブラリのみで型・必須項目・整合性を検証
- __main__.py：保存済みJSONのオフライン検証CLI
- tests/：模擬データの単体テスト（実際の実験条件なし）
- configs/、adapters/、runner/、recording/、evaluation/：次工程用の名前空間。
  現工程では責務の定義に限定し、実装を装わない。

## 記録契約の概要
| レコード | 主な項目 |
|---|---|
| trial | run/pair/condition ID、モデル・checkpoint・revision、suite/task ID、推論seed・環境seed、初期状態番号・qpos/qvel、元の指示と供給文字列・SHA256、外部情報命題、制御方式、最大ステップ |
| policy_call | 実際の入力ID、attention mask（取得できなければnull）、整形文字列、入力上限・切り捨て方向、元指示と命題ごとの保持判定・根拠、チャンク生成有無 |
| step | 1始まりの環境ステップ、policy call ID、観測画像等の参照、実行前後qpos/qvel、ロボット・場面・接触状態の参照、モデル固有の行動、環境入力7次元、報酬、終了と成功の別記録 |
| outcome | 完了・中断・エラー、終了理由、ステップ数、環境成功判定、terminal自動reset前の状態記録の確認 |
| assessment | 入力保持、行動反応、意味整合反応、操作達成、基本操作能力、要因解明を別々に記録。比較run・情報ID・根拠を保持 |

詳しい取り決めは DATA_CONTRACT.md を参照。
JSON Schemaは各記録の形状を定義し、Python検証器は記録間の整合性も検証する。
このスキーマの存在だけでログが取得できるとは判断しない。

## Muse向け実施手順（pasaana）
1. ZIPをpasaanaのホームに転送し、内容を確認する。
2. 対象は個人リポジトリ ~/2026-graduation-thesis-2-uryu のみ。
   research/reasoning_transfer が既に存在する（シンボリックリンク含む）場合は停止する。
   展開先research自体がシンボリックリンクの場合も停止する。
3. リポジトリに移動し、既存ファイルを上書きしない方法（unzip -n）で展開する。
   ZIP内のファイルはすべて research/reasoning_transfer/ 配下にある。
   展開前にgit status --shortを控える。
4. モジュールのルートではなくリポジトリ直下で以下を実行する。

```bash
cd ~/2026-graduation-thesis-2-uryu
PYTHONDONTWRITEBYTECODE=1 ~/micromamba/envs/actionatlas/bin/python -m unittest discover -s research/reasoning_transfer/tests -v
PYTHONDONTWRITEBYTECODE=1 ~/micromamba/envs/actionatlas/bin/python -m research.reasoning_transfer --help
git status --short
git diff --check
```

単体テストは17件、すべてOKを期待する。各コマンドの終了コードを確認する。
CLIは今後の実データの検証用。ここで実データ、評価条件、指示文を作らない。
テストはメモリ内の架空の数値と識別子しか使わず、モデルや環境をimportしない。
追加パッケージのインストールも不要。

## Museの返却物・完了条件
- hostname、作業ディレクトリ、ZIPのSHA256
- 展開前に新規ディレクトリが存在しなかったか
- 17テストの成否、CLI help、各終了コード
- 展開前後のgit status --short、git diff --checkの結果
- 新規ファイル一覧、既存ファイルの変更の有無
- 実験なし、既存コード変更なし、commit/pushなしの確認

異常時は停止して報告する。推論、LIBERO実行、再生、試行追加、
プロンプト／タスク設計、学習、能力転移、commit、pushは実施しない。
工程34-2（記録器実装）は別の指示を待つ。
