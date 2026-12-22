# 工程34-6 汎用評価集計モジュール

`aggregate_records.py` は、工程34-1のepisode bundle
（`trial` / `calls` / `steps` / `outcome`）とassessment記録を検証してから
件数だけを集計する。A〜Dの再判定、新しい採点基準、割合の計算はしない。

## 集計定義

- 分母: episode数、命題（information）数、assessment数。
- モデル別（smolvla / pi05 / xvla）と全体について、情報ラベル別
  （A〜D、OUT、HOLD）の命題数、複数ラベル命題数、タスク結果
  （success / failure / no_judgment）を出す。
- 複数ラベルの命題は各ラベルに数えるため、ラベル別件数の合計は
  命題数を超えることがある。複数ラベル件数を別に明記する。
- assessment項目（input_retention、behavior_response、semantic_alignment、
  execution_achievement、mechanism、basic_operation）ごとに
  pass / fail / unknown / not_assessed の件数と分母を、全体とモデル別に出す。
- 未評価（unknown / not_assessed）と成功判定なし（no_judgment、エラー・
  中断を含む）は失敗として数えない。
- タスク成功と意味整合性（semantic_alignment）は別々の件数として出す。

## 入力の検証

集計前に全episode bundleを `validate_episode`、全assessmentを
`validate("assessment", ...)` で検証する。run_idの重複、未知のrun_idや
info_idを参照するassessment、同一（run_id、criterion_id、info_ids）の
assessment重複は集計を止める。分類規則v1.0とスキーマは変更しない。

## CLI

```
python -m research.reasoning_transfer.evaluation.aggregate_records \
    --episodes bundle1.json [bundle2.json ...] \
    [--assessments assessment1.json ...] \
    --output aggregate.json
```

入力ファイルは記録オブジェクト1件でもリストでもよい。出力ファイルが
既に存在する場合は上書きせず終了する。出力先ディレクトリは作成しない。
VLA・LIBERO・GPUは使用しない。
