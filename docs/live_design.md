# alt_burst ライブ設計（$50k 規模・ロング単方向バースト捕捉）

最終更新: 2026-06-26 / 対象AUM: ~$50k（検証でエッジが残るレンジ）

## 0. 別リポジトリ前提（最重要の設計制約）
`alt_burst` は `pair_trades` と**別レポジトリ**。実行時に pair_trades のコード/データを
import・参照**しない**。設計パターン（ports&adapters, 冪等OMS, causal MarketData）は
**再実装**で踏襲する。研究で pair_trades のデータ/コードを借りたのは検証フェーズ限定。
- 履歴klines: ライブ収集器が **Bybit/Binance から直接** 全114銘柄を取得・増分維持（自己完結）。
  初回は FLOOR=2020 から全履歴をバックフィル（`fetch_lighter_new.py` と同方式を内製化）。
- 研究用 `programs/dutil.py`（pair_trades 参照）は**研究専用**。ライブは `live/` 配下で完結。

## 1. 戦略仕様（検証で確定したもの）
- **ターゲット**: 各時間足 t で「48h以内に +20% 到達」を当てるロング。
- **モデル**: 倹約LightGBM（21特徴 = H2ボラ圧縮 + H8モメンタム/ブレイクアウト + H3出来高）。
  全部入りより高精度・高頑健（pooled AUC 0.783, within-AUC 0.699, top1%精度43.5%）。
- **ユニバース**: HL∩Lighter 96 + Lighter単独crypto 18 = **114銘柄**（トークン化株式/商品は除外）。
- **エントリー**: 毎時、全銘柄をスコア化 → スコア上位（しきい値 = 学習データ上位~1%分位）→
  **流動性フィルタ**（建玉notional ≤ 該当銘柄の時間出来高ADVの一定割合, 既定30%）を通過した銘柄。
- **サイジング**: 1銘柄あたり W_MAX=0.02〜0.06×equity（小建玉分散）、総エクスポージャー上限
  MAX_GROSS=0.6、**段階的ドローダウン・スロットル**（cap=0.15: 資金がピークから下落中は
  `size *= max(0, 1 - dd/0.15)` で連続的に縮小）。同一銘柄の同時建ては1つ。
- **エグジット**: TP=+20%（メイカー指値で待つ）。**時間ストップ48h**で未到達なら成行/指値で決済。
  ストップロスは**置かない**（検証でDD悪化＝噴く前の押しで損切り→再損切りの連鎖を確認）。
- **期待値（$50k, 現実的slip控除後）**: CAGR +9〜16%、真DD(bar単位)~15%、平均slip ~1.5%。

## 2. アーキテクチャ（hexagonal, 自己完結）
```
live/
  config.py            戦略パラメータ・ユニバース・しきい値（単一の真実源）
  ports.py             Protocol: MarketData / Broker(Trading) / Account / Clock
  domain/              純関数（発注なし・テスト対象＝研究と数値一致を担保）
    features.py        causal特徴量（programs/features.build_symbol と同一式を移植）
    model.py           LightGBM 学習/ロード/スコア（walk-forward 再学習）
    sizing.py          DDスロットル + 流動性キャップ + 建玉サイズ（capacity.py 由来）
    exits.py           TP / 時間ストップ判定
    portfolio.py       建玉・equity・drawdown 追跡
  adapters/
    data_bybit.py      1h klines REST（履歴+増分, 自己完結データ源）
    data_venue.py      HL/Lighter 実勢価格・板深さ・funding（執行・キャップ用）
    broker_paper.py    BrokerPort のペーパー実装（まず自走）
    broker_hl.py       BrokerPort 実装（要 private key, 後段）
    broker_lighter.py  同上（Lighter は taker 0 手数料）
  app/
    collector.py       1h ごと klines 増分取得 → ローカル store
    order_manager.py   冪等発注・部分約定集約（決定論 clientOrderId）
    engine.py          1h tick: スコア→選定→サイズ→目標建玉→発注差分
    runner.py          スケジューラ（毎時境界+数分で実行）/ 起動・復旧
```
ports で実装を差し替え（paper↔実取引所、live↔sim）。domain は I/O 無しでユニットテスト可能。

## 2.5. データ要件 — **tick/L2アーカイブは不要**（pair_trades との決定的な差）
検証で確定: 倹約モデルの21特徴は**全て1h OHLCV由来**。tick由来フロー(H6 CVD/OFI/big_share)は
タイミングのwithin-AUC 0.511＝ほぼ無力で、外した方が高精度だった。よって:
- **重いtick/L2収集（FlowCollector・板アーカイブ）は丸ごと不要** → ライブが大幅に簡素化。
- 必要なのは (1) **1h klines**（シグナル＋ADV流動性, REST増分で十分）、
  (2) 執行時の **best bid/ask と浅い板深さ**（venueルーティング・slip確認用の軽量スナップショット）。
- 過去tickアーカイブ・常時WS約定集計は持たない。`adapters/data_venue.py` は発注時スナップのみ。

## 3. データフロー（causal 厳守）
1. `collector` が毎時、確定足（直近の閉じたバー）まで klines を増分取得しローカル保存。
2. `engine` が `as_of=直近確定バー` で特徴量を構築（**未確定の現在進行バーは使わない**＝先読み防止）。
3. モデルでスコア → 選定 → サイジング → 目標建玉（target book）。
4. 現建玉との差分を `order_manager` 経由で発注（冪等）。
5. exits を評価し TP指値の維持/時間ストップ決済。

## 4. モデル運用（再学習）
- **初回**: 全履歴で walk-forward 検証済みの倹約モデルを、全データ学習で本番モデル化。
- **再学習**: 週次（または月次）で最新までを使い再フィット。`scale_pos_weight` で不均衡補正。
- しきい値はライブで分位が変わらないよう**学習データから固定算出**し保存。
- モデル/しきい値/特徴量リストは `live_state/` に versioned 保存（再起動跨ぎで一貫）。

## 5. リスク管理
- **DDスロットル**（domain/sizing）: ライブ実現equityのピーク比で新規サイズ縮小（反応的で十分＝
  検証で先行リスクオフ指標は無効と判明、真DDは保有建玉の含み損が主因→エクスポージャーが唯一の레バー）。
- **流動性キャップ**: 建玉 ≤ ADV×MAXPART。薄い銘柄（DIA/DOLO等 1〜10k/h）は実質除外される。
- **総エクスポージャー上限** MAX_GROSS。1銘柄上限 W_MAX。
- **ヘルスチェック/フェイルセーフ**: データ未取得・健全銘柄率 < 50% なら新規建てを見送り（保有は維持）。
- **冪等性**: 決定論 clientOrderId で再起動後の二重発注防止。

## 6. 執行（ロング単方向＝ペア中立ロジックは不要）
- メイカー指値の chase（HL はテイカー厳禁／Lighter はテイカー0だが基本メイカー）。
- venue ルーティング: 銘柄ごとに HL/Lighter の実勢スプレッド・板深さ・funding を見て有利側へ。
- TP は +20% の指値を建玉と同時に置き、約定/キャンセルを管理。
- 時間ストップ: 48h 到達でメイカー指値→未約定なら段階的に成行寄せ。

## 7. 運用・観測
- ロギング: 各 tick のスコア上位、発注/約定、equity/DD、slip 実測。
- 監視: 健全銘柄率、未受信接続、API レート、ポジション乖離。
- まず **paper（broker_paper）で 2〜4 週間自走**し、実約定slip・ヒット率が検証値と整合するか確認 →
  実 broker（key投入）へ。

## 8. 段階導入
1. **collector + 履歴バックフィル**（自己完結データ源確立）。
2. **engine + paper broker** で read-only 自走（発注なし→ペーパー約定）。
3. domain のユニットテスト（特徴量・サイジングが研究値と一致）。
4. **実 broker（HL/Lighter, key）** を小資金で接続、paper と並走比較。
5. しきい値・再学習・venueルーティングのチューニング。

## 8.5. 実装状況（2026-06-26, Lighterのみ・資金移動なしまで完了）
**完了（資金変動なし）**:
- `live/adapters/lighter_md.py`: Lighter読取（114銘柄→market_id全マップ, best bid/ask, funding,
  口座731025読取）。**Lighterは手数料0**（maker/taker）。
- `live/adapters/lighter_broker.py`: SignerClient（api_key_index=4, account_index=731025）。
  `check_client: OK`（認証成功）。**`LIVE_SUBMIT`未設定時は sign_create_order で署名のみ＝送信しない**。
- `live/domain/features.py`: 自己完結の倹約21特徴（研究版と数値diff=0でparity確認済）。
- `live/train_model.py`: 本番モデル学習・保存（live_state/, threshold=0.9108）。
- `live/app/{order_manager,engine,selftest}.py`: 1tick エンドツーエンド自走。
- **実証**: 発火時刻(2026-06-06 05:00, equity$50k)で ZEC/WLD/USELESS が発火→各$2000の
  エントリー＋TP(+20%)注文を**Lighter上で署名成功（dry, 送信なし）**。

**実発注テスト 完了（2026-06-26, 実資金・最小ロット）**: `live/app/order_test.py` で ONDO に
post-only買い指値 @0.261（$10.50, best bid -15%）を**実発注**→板着座確認(order_index取得)→
**キャンセル成功**→消滅確認。建玉なし・残高$40.76不変。place→confirm→cancel ライフサイクル実証。

**レバレッジ運用（5xまで・margin最小化・分散）実装済**:
- `lighter_broker.set_leverage(market_id, 5, cross)` で5x設定（ONDOで動作確認, err=None）。
- `sizing.min_lot_mode`: 各建玉を取引所最小($10)で建て、`target_gross`(=実効notional/equity)まで
  銘柄分散。DDスロットルは建玉「数」を絞る。検証: $40で 1.5x→6銘柄, 5x→20銘柄, -18%DDで新規停止。
- engine はエントリー前に対象市場へ5xを設定し、min-lotで分散建て。
- **重大注意**: レバレッジは損益とDDを倍率分**増幅**。研究の真DD~15%は無レバ$50k基準。実効グロス G×
  なら 生DD≈15%×G（5x全力→~75%＝清算危険）。既定 `target_gross=1.5`（DD~22%目安）。要ユーザー確認。

**継続稼働デーモン 稼働中（2026-06-26〜, 実トレード自走）**:
- `live/adapters/collector.py`: 自己完結 1h klines収集（Bybit主/Binance副, 増分, pair_trades非依存）。
  全114銘柄を最新まで更新済（data/klines_1h を vendoring+増分で自己完結化）。
- `live/app/runner.py`: 毎時1tick（データ更新→スコア→5x設定→min-lot分散エントリー+TP指値）。
  equity=実available_balance, target_gross=3x(ユーザー指定), leverage_ceiling=5x, min_lot=$10。
  既存口座建玉(18件)は `avoid_external` で回避。状態は live_state/positions_live.json に永続化。
- `live/app/engine.py`: 状態永続化＋ライブ照合エグジット（TP約定はreconcileでslot解放、
  時間ストップ48hは cancel_all_market→reduce-only成行 で安全クローズ＝二重売り防止）。
- `live/app/daemon.sh`: 毎時HH:02に runner を実行する常駐デーモン（LIVE_SUBMIT=1）。
  稼働中。停止: `touch live_state/STOP`。ログ: `live_state/daemon.log`。
- Lighterは手数料0。発火時に実 min-lot ロング（$10×最大~12銘柄@3x, $40口座）を建てTP+20%指値を置く。

**残注意**: (1) 共有口座（既存18建玉とクロスマージン共有）— 損失は$40口座に限定だが相互margin影響あり。
(2) デーモンはこのセッション/サンドボックス終了で停止しうる→恒久運用はユーザーのログインシェルで
`nohup bash live/app/daemon.sh &` 推奨。(3) 時間ストップの reduce-only 成行クローズは初回48h以内に実地確認。
(4) モデルしきい値0.9108は6/21学習; 週次再学習予定。

**実発注前に解決すべき事項**:
1. **残高**: 口座731025は**$40.76**（設計$50kの約1/1000）。Lighter最小注文$10のため、$40では
   分散運用不能（W_MAX0.04→$1.6/建玉<$10）→sizingが全件スキップ（正しく動作）。入金 or 極小集中運用の判断。
2. **既存建玉17件**: 別運用の建玉か。エンジンは自分のclientOrderIdで管理するが、共有口座での衝突可否を確認。
3. **データ鮮度**: klinesストアは2026-06-21まで（研究データ）。実運用前に **collector（Bybit/Binance
   1h増分）を内製化**して最新足を供給（自己完結データ源）。`programs/fetch_lighter_new.py` の方式を `live/` へ。

## 9. 未決（要ユーザー確認）
- 取引所: HL / Lighter / 両建てルーティング（既定: 銘柄ごとに有利側、まず流動性の高い方）。
- 初回は paper 自走から（推奨）か、即実弾小ロットか。
- 再学習頻度（既定: 週次）。
- API key 投入タイミング（実 broker 接続時に都度依頼）。
