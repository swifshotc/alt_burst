"""Exchange on-chain flow proxy from DefiLlama CEX transparency:
daily per-token wallet BALANCE history per CEX -> netflow = balance change.
Hypothesis (user): withdrawals (balance down) = accumulation -> pump precursor;
deposits = incoming sell pressure.

Features (daily, ffilled to 1h with +2h availability lag, aggregated across
binance/bybit/okx/bitget/mexc/gate-io/kucoin/htx):
  ef_flow1/3/7 : pct change of total exchange balance over 1/3/7d (clipped)
  ef_flow_z    : 1d flow z-score vs trailing 30d
  ef_bal_z     : balance level z vs trailing 90d
  ef_breadth   : share of CEXs with balance DOWN over 3d (withdrawal breadth)
Tests: (a) incremental OOF vs parsimonious champion on H24 target,
       (b) single-feature AUC on fired-trade win/lose (meta_trades_H24).
"""
import os, sys, json, urllib.request, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
CDIR = os.path.join(DATA, "cex_flows")
os.makedirs(CDIR, exist_ok=True)
SLUGS = ["binance-cex", "bybit", "okx", "bitget", "mexc", "gate-io", "kucoin", "htx"]


def base(canon):
    return canon[4:] if canon.startswith("1000") else canon


def load_cex(slug):
    f = os.path.join(CDIR, f"{slug}.json")
    if not os.path.exists(f):
        d = json.load(urllib.request.urlopen(f"https://api.llama.fi/protocol/{slug}", timeout=120))
        json.dump(d.get("tokens") or [], open(f, "w"))
    return json.load(open(f))


universe = {base(c): c for c in dutil.symbols()}
# per-symbol, per-cex daily balance series
bal = {}   # sym -> DataFrame(index=date, cols=slug)
for slug in SLUGS:
    tok = load_cex(slug)
    print(f"{slug}: {len(tok)} days", flush=True)
    for row in tok:
        dt = pd.Timestamp(row["date"], unit="s", tz="UTC").floor("D")
        for tsym, amt in row["tokens"].items():
            if tsym in universe:
                bal.setdefault(tsym, {}).setdefault(slug, {})[dt] = float(amt)

parts = []
for tsym, per in bal.items():
    B = pd.DataFrame(per).sort_index()
    if len(B) < 60:
        continue
    B = B[~B.index.duplicated()]
    tot = B.sum(axis=1, min_count=1)
    g = pd.DataFrame(index=B.index)
    g["ef_flow1"] = tot.pct_change(1).clip(-0.5, 0.5)
    g["ef_flow3"] = tot.pct_change(3).clip(-0.5, 0.5)
    g["ef_flow7"] = tot.pct_change(7).clip(-0.5, 0.5)
    g["ef_flow_z"] = (g["ef_flow1"] - g["ef_flow1"].rolling(30, min_periods=10).mean()) / \
                     (g["ef_flow1"].rolling(30, min_periods=10).std() + 1e-9)
    lt = np.log1p(tot)
    g["ef_bal_z"] = (lt - lt.rolling(90, min_periods=30).mean()) / (lt.rolling(90, min_periods=30).std() + 1e-9)
    chg3 = B.pct_change(3)
    g["ef_breadth"] = (chg3 < -0.005).sum(axis=1) / B.notna().sum(axis=1).clip(lower=1)
    g["sym"] = universe[tsym]
    g["avail_ts"] = g.index + pd.Timedelta(hours=26)   # snapshot D usable from D+26h (causal)
    parts.append(g.reset_index(drop=True))
ef = pd.concat(parts, ignore_index=True)
ef["avail_ts"] = ef["avail_ts"].astype("datetime64[ms, UTC]")
EF = [c for c in ef.columns if c.startswith("ef_")]
print(f"flow syms={ef.sym.nunique()}/{len(universe)}", flush=True)
ef.to_pickle(os.path.join(DATA, "exch_flow_daily.pkl.gz"))

# ---- (b) fired-trade win/lose AUC ----
from sklearn.metrics import roc_auc_score
t = pd.read_pickle(os.path.join(DATA, "meta_trades_H24.pkl.gz")).sort_values("ts")
ef2 = ef.sort_values("avail_ts")
t2 = pd.merge_asof(t[["sym", "ts", "win", "ret", "year"]].sort_values("ts"), ef2,
                   left_on="ts", right_on="avail_ts", by="sym",
                   tolerance=pd.Timedelta("3D"))
print(f"\n-- fired trades with flow data: {t2[EF[0]].notna().sum()}/{len(t2)} --")
for c in EF:
    v = t2[c].astype(float); mk = np.isfinite(v)
    if mk.sum() < 200:
        continue
    print(f"  {c:12s} n={mk.sum():4d} AUC={roc_auc_score(t2.win[mk], v[mk]):.3f}")

# ---- (a) incremental OOF on H24 panel ----
import lightgbm as lgb
H = 24
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]
p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p = pd.merge_asof(p, ef2, left_on="ts", right_on="avail_ts", by="sym",
                  tolerance=pd.Timedelta("3D"))
print(f"panel coverage={p[EF[0]].notna().mean():.2f}", flush=True)
y = p["y"].values; bs = y.mean(); nf = 5
emb = pd.Timedelta(hours=H)


def run(cols, tag):
    yy = p["y"].values; sa = p["sym"].values
    X = p[cols].values.astype(np.float32)
    oof = np.full(len(p), np.nan)
    uu = np.sort(p["ts"].unique()); cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]
    for k in range(nf):
        tr = (p["ts"] < (uu[cc[k]] - emb)).values
        te = ((p["ts"] >= uu[cc[k]]) & (p["ts"] <= uu[cc[k + 1] - 1])).values
        if tr.sum() < 30000 or te.sum() < 3000:
            continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - bs) / bs),
                      lgb.Dataset(X[tr], yy[tr]), num_boost_round=250)
        oof[te] = m.predict(X[te])
    mk = np.isfinite(oof)
    df = pd.DataFrame({"sym": sa[mk], "y": yy[mk], "p": oof[mk]})
    wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
    line = ""
    for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
        s = df.p >= df.p.quantile(q)
        line += f" {lab}prec={df.y[s].mean():.4f}"
    print(f"[{tag}] feats={len(cols)}{line} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f}", flush=True)


run(PARS, "champion (H24)")
run(PARS + EF, "pars + EXCH-FLOW")
