# データ契約 v1.0（工程34-1）

## 設計の前提
記録単位と分類は別物である。A〜Dは外部情報の命題ラベル。
条件識別子は任意のIDであり、BASE/CONTROL/EXTRAやA〜Dに固定しない。
pair_idは将来の対応比較用。これらの一致だけで比較可能とは判断しない。
分類規則v1.0を変えない。記録契約v1.0は独立の版番号。

## 共通ルール
UTF-8 JSON、有限数値のみ、必須キーを明記、不明はnullable項目でnullまたは
明示したunknown/not_assessed。評価できないことを失敗や0に置き換えない。
未知キーは拒否。run_id等は英数字と _ . - に限定。
大きな画像・状態・接触記録は、本体とは別のファイルにして相対パスとSHA256を記録する。
参照の基準はrun保存ディレクトリ。絶対パス、親ディレクトリ参照は禁止。
現検証器は参照文字列の妥当性のみ確認し、ファイルの存在・内容・SHA256一致は確認しない。
供給指示のSHA256だけはUTF-8文字列から計算して照合する。

## trial
initial_state.index はベンチマーク初期状態番号であり、時刻ではない。
qpos/qvelはreset後・初回行動前の実際の値。
policy_seedとenvironment_seedは区別する。今後runnerで設定位置を確認する。
checkpoint_revision等は不明ならnullとし、確定した比較では欠落を解消する。
情報は意味単位でinfo_idを付ける。labelsはA〜Dの単数または複数。
OUT/HOLDは単独。分割可能な命題は別info_idにする。真偽を検証済みとする場合は根拠が必要。
original_instructionとsupplied_instructionは別々に記録する。後者のハッシュを検証する。
本契約は供給方法を定義しない。非言語の情報はform/source_ref等で記述できるが、
実際の非言語入力テンソルの記録は将来拡張（現段階の接続対象は言語入力）。
environment_metadataは環境・実行構成等の詳細への任意参照。

## policy_call と step
policy_callは実際の入力処理・行動生成呼び出し単位。チャンク再利用なら同じ
policy_call_idを複数stepから参照できる。新しい前処理呼び出しを記録した場合は別ID。
stepは関連callの最初の使用時刻と整合させる。
capture_status=actualはその呼び出しから取得した実トークンIDを指す。
静的なトークナイザ予測値をactualとして記録しない。
attention_mask、rendered_text等は取得不可能ならnullだが、入力保持の主張には
十分な証拠が別途必要。各info_idをretentionで列挙し、不明ならunknown。
発生ステップと状態番号を区別：初期state_index=0、step=nの前=n-1、後=n。
観測参照は行動前状態に対応。存在しない観測を作らない。
native_actionは当該stepに対応するモデル固有の出力（前変換、取得不可ならnull）であり、
environment_action_7dは実際に環境に渡した7次元の数値。
モデル間のnative_action次元や制御方式を統一しない。制御方式が異なる場合、7次元でも
そのまま同じ意味の運動として比較しない。状態座標・イベントなどで比較する。
state_afterは環境step直後、reset前。qpos/qvelは必須。
scene_state_ref等の詳細ファイル形式、座標系、接触記録法、画像符号化は34-2以降で定義する。
空の観測参照やnullの詳細状態は形状上は有効だが、実験準備完了を意味しない。
前後qpos/qvelは隣接stepで完全一致するよう同じ状態スナップショットを使う。
自動reset後の状態をterminalとして記録しない。

## outcome
完了とエラー/中断を区別。エラー/中断なら最終成功判定はnull。
max_stepsによる打ち切りはループ側終了として記録。
terminatedを成功の代用にしない。environment_successは環境の実測判定。
終端の自動reset前記録を確認した場合のみtrue。検証器はフラグを検査するが、
実際のシミュレータ呼び出しを観測して保証するものではない。
terminatedとtruncatedがともに真ならstop_reasonはterminated（両フラグは保持）。

## assessment
行動結果と情報活用を同一視しない。判定はpass/fail/unknown/not_assessed。
各判定に根拠と説明を添える。意味整合のpassには保持・反応のpassと比較runが必要。
これらは必要条件であって因果的妥当性の自動証明ではない。
基本操作能力、操作達成、要因解明は別判定。後続実装で比較条件・指標・根拠を検証する。
評価の方法、採点基準、具体的なタスク、追加文は現工程では定義しない。

## CLI
各JSONを trial / policy_call / step / outcome / assessment として検証できる。
episodeモードではトップレベルに trial, calls, steps, outcome の4キーを持つ
集約JSONを入力し、run ID、初期状態、step順、call対応、情報ID、終了結果を検証する。
実データ保存方式や集約ファイルの生成は今後の記録器の責務。
異常は例外・非ゼロ終了。ファイル書き込みなし。
