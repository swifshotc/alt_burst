"""Does microstructure (OI dynamics, taker flow, L/S ratio, order-book imbalance)
improve SYMBOL SELECTION / the 48h burst signal, incrementally over the
parsimonious OHLCV model? Same protocol as tick_value.py (walk-forward OOF,
pooled & within-symbol AUC, top-1% precision).

Microstructure features, all causal (known by hourly close t):
  OI/flow (Binance 5min metrics -> 1h last): oi_val, oi_chg_1/6/24h, oi_px_div,
     taker_bs (taker buy/sell vol ratio), taker_bs_6h, lsr_top, lsr_acct, lsr_chg.
  Book (orderbook_1h, pair_trades): rel_spread, microprice_dev, imb_5/10/25/50,
     depth_total, depth_imb_25.
"""
import os, glob, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import dutil
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
MET = os.path.join(DATA, "micro", "metrics")
PT = "/home/tc/trading/pair_trades/analysis/basic_logic/data"
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
BMAP = lambda s: s + "USDT"

def metrics_1h(sym):
    fs = sorted(glob.glob(os.path.join(MET, f"{BMAP(sym)}-*.csv")))
    fs = [f for f in fs if os.path.getsize(f) > 0]
    if not fs:
        return None
    d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    d["t"] = pd.to_datetime(d["create_time"], utc=True)
    d = d.sort_values("t").set_index("t")
    oi = d["sum_open_interest_value"].astype(float)
    tk = d["sum_taker_long_short_vol_ratio"].astype(float)
    lt = d["sum_toptrader_long_short_ratio"].astype(float)
    la = d["count_long_short_ratio"].astype(float)
    h = pd.DataFrame(index=oi.resample("1h").last().index)
    oih = oi.resample("1h").last()
    h["oi_chg_1"] = oih.pct_change(1)
    h["oi_chg_6"] = oih.pct_change(6)
    h["oi_chg_24"] = oih.pct_change(24)
    h["taker_bs"] = tk.resample("1h").mean()
    h["taker_bs_6h"] = tk.resample("1h").mean().rolling(6).mean()
    h["lsr_top"] = lt.resample("1h").last()
    h["lsr_top_chg"] = lt.resample("1h").last().pct_change(6)
    h["lsr_acct"] = la.resample("1h").last()
    px = dutil.klines(sym, "1h")["close"].reindex(oih.index).ffill()
    h["oi_px_div"] = h["oi_chg_6"] - px.pct_change(6)
    h["sym"] = sym
    return h.reset_index().rename(columns={"t": "ts", "index": "ts"})

def book_1h(sym):
    p = os.path.join(PT, "orderbook_1h", f"{sym}.pkl.gz")
    if not os.path.exists(p):
        return None
    d = pd.read_pickle(p)
    d["ts"] = pd.to_datetime(d["ts"], unit="ms", utc=True, errors="coerce")
    if d["ts"].isna().all():
        d["ts"] = pd.to_datetime(d["ts"], unit="s", utc=True, errors="coerce")
    d["depth_imb_25"] = (d["biddepth_25"] - d["askdepth_25"]) / (d["biddepth_25"] + d["askdepth_25"] + 1e-9)
    cols = ["rel_spread", "microprice_dev", "imb_5", "imb_10", "imb_25", "imb_50",
            "depth_total", "depth_imb_25"]
    out = d[["ts"] + cols].copy(); out["sym"] = sym
    return out

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
syms = p["sym"].unique()
mparts = [m for s in syms if (m := metrics_1h(s)) is not None]
bparts = [b for s in syms if (b := book_1h(s)) is not None]
met = pd.concat(mparts, ignore_index=True) if mparts else None
bk = pd.concat(bparts, ignore_index=True) if bparts else None
OI = [c for c in (met.columns if met is not None else []) if c not in ("ts", "sym")]
BK = [c for c in (bk.columns if bk is not None else []) if c not in ("ts", "sym")]
print(f"metrics syms={met['sym'].nunique() if met is not None else 0} feats={OI}")
print(f"book    syms={bk['sym'].nunique() if bk is not None else 0} feats={BK}")

if met is not None:
    p = p.merge(met, on=["ts", "sym"], how="left")
if bk is not None:
    p = p.merge(bk, on=["ts", "sym"], how="left")
p = p.sort_values("ts").reset_index(drop=True)
y = p["y"].values; base = y.mean(); syms_a = p["sym"].values
ut = np.sort(p["ts"].unique()); nf = 5
ci = [int(len(ut) * k / (nf + 1)) for k in range(1, nf + 2)]
emb = pd.Timedelta(hours=H)

def run(cols, tag, mask=None):
    pp = p if mask is None else p[mask].reset_index(drop=True)
    yy = pp["y"].values; sa = pp["sym"].values
    X = pp[cols].values.astype(np.float32)
    oof = np.full(len(pp), np.nan)
    uu = np.sort(pp["ts"].unique()); cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]
    for k in range(nf):
        tr = pp["ts"] < (uu[cc[k]] - emb)
        te = (pp["ts"] >= uu[cc[k]]) & (pp["ts"] <= uu[cc[k + 1] - 1])
        if tr.sum() < 30000 or te.sum() < 3000:
            continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr.values], yy[tr.values]), num_boost_round=250)
        oof[te.values] = m.predict(X[te.values])
    mk = np.isfinite(oof)
    df = pd.DataFrame({"sym": sa[mk], "y": yy[mk], "p": oof[mk]})
    wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
    s = df.p >= df.p.quantile(0.99)
    print(f"[{tag}] feats={len(cols)} n={mk.sum()} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f} top1%prec={df.y[s].mean():.4f} (base={df.y.mean():.4f})")

# evaluate on the subset where microstructure is present (fair comparison)
both = p[OI + BK].notna().any(axis=1)
print(f"\nrows with any microstructure={both.mean()*100:.0f}%  (eval on these)")
run(PARS, "parsimonious", mask=both)
if OI: run(PARS + OI, "pars + OI/flow", mask=both)
if BK: run(PARS + BK, "pars + book", mask=both)
if OI and BK: run(PARS + OI + BK, "pars + OI/flow + book", mask=both)
