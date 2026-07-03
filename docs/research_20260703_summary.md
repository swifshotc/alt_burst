# 網羅的新手法探索 総括レポート (2026-07-03)

## 目的
alt_burst(+20%パンプ予測)の PNL を高める新手法を、spot/derivatives の tick・板・
マルチ取引所・オンチェーン等あらゆるデータ軸で仮説検証する。

## 採用(バックテスト検証済み・ライブ未反映)
| # | 施策 | 効果 |
|---|---|---|
| 1 | **ターゲット切替 H48→H24**(+20%/24h, 同一21特徴, parsimony_model.py 24) | withinAUC 0.699→0.749。統合BT Calmar 3.77→4.80(コスト0)/1.17→1.48(コスト込) |
| 2 | **RET24フィルタ**(発火時 mom_24>閾値を除外, timing_bt env RET24_MAX) | per-trade +3.93→+5.22%。コスト込 RET0.30 で Calmar 1.48→**1.75** |
| 3 | サイズ配分 W_MAX0.10/MAX_GROSS1.0 | コスト0 CAGR +94%(DD~20%)。RET0.10併用セルは Calmar5.01 だが単一セル(過信不可) |

推奨構成:
- 小額 Lighter: H24, q0.99, market entry, TP30%, 期限48h, W0.10/MG1.0(+RET0.10 任意)
- 規模拡大時: 同上 W0.06/MG0.6 + RET24_MAX=0.30

## 棄却(全て確立プロトコルで検証: 5-fold walk-forward OOF, top-1%精度+within-AUC)
| 仮説 | 結果 |
|---|---|
| 長期蓄積特徴 2-8週 (long_accum.py) | top1% 0.435→0.412 |
| spot-perp構造 spot出来高シェア/basis/lead (fetch_spot.py, spot_features.py) | 0.435→0.423 |
| 系列DL GRU 生OHLCV168h (seq_dl.py, torch) | 単独0.387, アンサンブル一律悪化 |
| 上場経過日数/曜日/時刻/静的ADV (misc_feats.py) | 0.435→0.414(base rateは強烈: 上場30日内16% vs 1年超3.1%だが非定常) |
| メガターゲット +50%/168h (mega_target.py) | lift8.7x だが経済性劣悪(勝率46%, 中央値-3%, 保有142h) |
| tick 約定マイクロ (tick_case_control.py, 発火396件 case-control) | クジラ大口・買い圧全て~0.5。absorb 0.59-0.62 は分解の結果**価格(ret24)に帰着** → 施策2に転用 |
| ob500 板時系列 (ob500_case.py) | パイロット(n=60)の流動性引き上げ示唆は n=80(プール上限)で減衰、未確認クローズ |
| メタラベリング負けフィルタ (meta_filter.py, SIG_EXCLUDE) | イベントレベル改善もポートフォリオ中立(スロット遊休のため) |
| 取引所入出金プロキシ (exch_flow.py, DefiLlama 8CEX日次残高) | 選別悪化・勝敗z<2・方向が仮説と逆(入金→勝ち=MM在庫積み) |
| マルチ取引所 klines (fetch_xvenue.py, Gate/OKX/Bitget/MEXC 94銘柄) | 選別 0.269→0.262 悪化、勝敗 z<2 |
| TOPQ緩和 q0.97-0.95 / H48∪H24ユニオン / 短期限化(DL12-24) | 限界トレードは低品質。コスト込みで全滅 or 中立 |

## 構造的知見
1. **選別シグナルは完全飽和**: 11特徴ファミリー連続で「pooled AUCは微動、top-1%精度とwithinは不改善」。
   1h OHLCV 簡素モデルが情報の天井。
2. **年次成績差(2024爆発 vs 2025/26リーン)はレジーム**でありフィルタ・特徴では埋まらない。
   対処はエクスポージャー管理のみ。
3. **slotCAGR/capEff型プロキシは3度誤誘導** → 統合ポートフォリオBT必須。
4. スロットが遊休(平均同時~1.2)のため「悪いトレードを削る」系はポートフォリオでは効かない。
   効くのは「削って浮いた資金を張れる」コスト文脈のみ。
5. spot板の歴史データは世に存在しない(Bybit=perpのみ)。検証はライブL2ロギングのみ。

## データ資産(今回追加)
- data/klines_spot_1h/ (Bybit/Binance spot 1h, 114銘柄)
- data/klines_x/{gate,okx,bitget,mexc}/ (perp 1h, 86/98/108/101銘柄, 2023-01+; Gateのみ直近14ヶ月)
- data/cex_flows/*.json + exch_flow_daily.pkl.gz (DefiLlama 8CEX 日次トークン残高 ~3.5年)
- data/micro/tick_events.pkl.gz (発火396件のtick特徴) / ob500_events.pkl.gz (n=80板特徴)
- data/oof_pars_1h_H24.npy (H24モデルOOF) / meta_trades_H24.pkl.gz / meta_oof_H24.pkl.gz
- timing_bt.py 新env: TOPQ, DEADLINE_H, UNION_H, RET24_MAX, SIG_EXCLUDE

詳細な時系列ログは docs/findings.md 末尾を参照。

## 追補: タイムフレーム検証 (H-TF, 2026-07-03 続き) — セッション最大の発見
ユーザー質問「1m/5m/15m/30mは検討したか」→ 15m/30mベースのシグナル生成が未検証だった。
panel_30m_H48(2020〜)/panel_15m_H96(2023〜)/5m再ターゲット(2024-06〜)を構築、+20%/24h、
parsimonious 21特徴(窓はバー数=細スケール同型)、tf_model.py。

| TF | top1%prec | withinAUC | 統合BT コスト0 (W0.06) | コスト込み (W0.06) |
|---|---|---|---|---|
| 5m  | 0.257 | 0.748 | - | - |
| **15m** | **0.290** | **0.763** | **Calmar 5.89** (TP20なら**7.91**, 2025+82%/2026+4%) | 1.51 |
| 30m | 0.278 | 0.732 | 5.11 (W0.10: 6.81) | **1.84** |
| 1h  | 0.269 | 0.750 | 4.64 | 1.48 (RET0.30で1.75) |

- **スイートスポットは15m**(5mはノイズ支配で反転)。効果の源泉は「セットアップを最大45分早く
  捕捉して走り出す前に入る」— per-trade純益がコスト込みで+0.87→+1.94%(30m)と倍増。
- コスト0では15m+TP20/DL48/W0.06: CAGR+130%/DD16.5%/Calmar7.91、年次 {+330/+82/+4}。
  コスト込みでは30m/W0.06: Calmar1.84(1hの最良を無フィルタで超過)。
- RET24フィルタは細TFでは**有害**(30m: 1.84→1.52)— 細スケール特徴が既に伸びすぎを処理。
- ベストセル値は選択バイアス含み。「15m/30m ≫ 1h」自体は両コスト×近傍セルで頑健。
- 注意: timing_bt.py に SIG_TF/BAR_MIN env追加。サブ時間シグナルのMTM基準(mark0)は15m closeへ
  フォールバック(修正前はhourly辞書一致のみで:15/:30/:45発火を無言喪失=初回30m結果は半分欠落だった)。
- ライブ反映には: 15m klines収集(collector拡張)+15mモデル再学習+15分毎スコアリングが必要。

## ライブ反映 (2026-07-03 実施)
15mベースモデルをlive/に反映しデーモン再起動(旧デーモンは6/30に停止していた・ポジション無しでクリーン切替):
- config.py: tf=15m, signal_bar_minutes=15, horizon_bars=96(モデル), deadline_h=48(タイムストップ),
  entry_mode=market, exit_mode=tp, tp=0.20
- collector.run_tf/update_symbol_tf: data/klines_15m ストア(45日ブートストラップ、8000バー上限、毎tick差分更新)
- klines_store: tf引数追加。market_data.timing_candles は15mストア読み(APIフォールバック)
- engine: deadline=fire_ts+deadline_h時間、fire_ts=バーclose(as_of+15m)
- train_model: panel_15m_H96で学習 → live_state/ thr(q0.99)=0.9305 (version 2026-07-03)
- features パリティ: research panel_15m_H96 と live compute() の diff=0 (WIF/ZEC検証)
- daemon.sh: 毎tick(15分毎)リフレッシュ+スコア。dryテストでBIRB発火・$10署名を確認後、
  state初期化して LIVE_SUBMIT=1 で再起動 (2026-07-03 01:07Z, pid管理)
- 残高$58.84、既存48口座ポジションはavoid_externalで回避
