# 工程34-2：共通エピソード記録器

episode_recorder.py は、呼び出し側が取得済みの trial / policy_call / step を
メモリ上で集約し、既存データ契約検証後に1エピソードJSONへ保存する薄い層です。
VLA・MuJoCo・LIBEROをimportせず、環境をstepしません。

利用順序：
1. EpisodeRecorder(trial) を作る。
2. 各policy invocationの実測記録を record_policy_call(call) で追加。
3. 各環境step記録を record_step(step) で追加。
4. finalize(output_dir) で記録間整合性を検査して、一度だけ保存する。

チャンク方式では同じpolicy_call_idを複数stepから参照できます。
初期状態indexは時刻ではなくLIBERO等の初期状態番号です。
step n の前後状態indexは n-1, n。終了時の環境resetより前の状態を渡してください。
environment_successは環境の成功フラグとして記録し、terminatedから推測しません。

保存は一時ファイルを同じ出力先に作り、os.linkで排他的に公開します。
同名出力があれば上書きせずFileExistsErrorとなります。削除・置換もしません。
出力先ディレクトリは必要なら作成します。保存結果はJSON bundle形式です。
CLI確認：python -m research.reasoning_transfer episode <bundle.json>

記録器は、トークン列・画像・状態参照の真偽や内容、分類の正しさ、情報活用、
評価妥当性を自動判定しません。呼び出し元が実際に取得して根拠とともに渡します。
非完了・エラー・中断runの記録API、実環境状態取得、画像保存、クラッシュ回復、
同時書き込み、モデルアダプタ接続は未実装で、別途の工程です。
現段階のテストは架空のfixtureだけを使用します。

単体テスト：
PYTHONDONTWRITEBYTECODE=1 python -m unittest research.reasoning_transfer.tests.test_episode_recorder -v
