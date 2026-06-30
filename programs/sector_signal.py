"""SECTOR CONTAGION: does same-sector peer action (excluding self) predict this
coin pumping? Last untested feature idea. Categories hand-labeled from domain
knowledge. Causal peer aggregates at t. Incremental vs parsimonious champion;
judged on top-1% precision + within-symbol AUC.
"""
import os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]

SECTOR = {}
def _add(cat, syms):
    for s in syms.split(): SECTOR[s] = cat
_add("meme", "1000BONK 1000FLOKI 1000PEPE 1000SHIB 1000TOSHI DOGE WIF POPCAT PENGU FARTCOIN TRUMP SPX USELESS PIPPIN BIRB PUMP CHIP ROBO MOODENG")
_add("l1", "BTC ETH SOL ADA AVAX APT SUI NEAR DOT HBAR ICP SEI TIA BERA S TRX BNB LTC BCH XLM XRP XMR FIL CRO MON IP 0G FOGO MEGA DASH")
_add("l2", "ARB OP POL STRK ZK LINEA MNT AZTEC ZORA")
_add("defi", "AAVE UNI CRV LDO PENDLE ENA ETHFI MORPHO GMX DYDX SYRUP RESOLV JTO JUP AERO SKY WLFI HYPE ASTER AVNT MYX BB DOLO LIT")
_add("ai", "TAO VIRTUAL ARC KAITO GRASS WLD VVV NMR")
_add("infra", "PYTH LINK QNT DIA EIGEN PROVE ZRO DUSK")
_add("rwa", "ONDO PAXG XPL STABLE STBL")
_add("misc", "2Z APEX CC EDEN EDGE FF RIVER SKR MET AXS BIO")

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz")).sort_values("ts").reset_index(drop=True)
p["sect"] = p["sym"].map(SECTOR).fillna("misc")
print("sector counts:", dict(p.groupby("sect")["sym"].nunique()), flush=True)
p["_flagpump"] = (p["mom_3"] > 0.05).astype(float)

# causal peer aggregates within (ts, sect), EXCLUDING self
g = p.groupby(["ts", "sect"])
n = g["mom_6"].transform("count")
SEC = []
for col in ["mom_6", "mom_24"]:
    gs = g[col].transform("sum")
    p[f"sect_peer_{col}"] = (gs - p[col]) / (n - 1).clip(lower=1)
    SEC.append(f"sect_peer_{col}")
gf = g["_flagpump"].transform("sum")
p["sect_peer_pumpfrac"] = (gf - p["_flagpump"]) / (n - 1).clip(lower=1); SEC.append("sect_peer_pumpfrac")
p["sect_peer_maxmom6"] = g["mom_6"].transform("max"); SEC.append("sect_peer_maxmom6")
# this coin's lag vs its sector (negative = laggard in a moving sector = catch-up)
p["sect_rel6"] = p["mom_6"] - p["sect_peer_mom_6"]; SEC.append("sect_rel6")
p["sect_rel24"] = p["mom_24"] - p["sect_peer_mom_24"]; SEC.append("sect_rel24")
p.loc[n <= 1, SEC] = np.nan
print("SEC feats:", SEC, flush=True)

y = p["y"].values; base = y.mean(); nf = 5; emb = pd.Timedelta(hours=H)
uu = np.sort(p["ts"].unique()); cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]

def run(cols, tag):
    yy = p["y"].values; sa = p["sym"].values
    X = p[cols].values.astype(np.float32); oof = np.full(len(p), np.nan)
    for k in range(nf):
        tr = (p["ts"] < (uu[cc[k]] - emb)).values
        te = ((p["ts"] >= uu[cc[k]]) & (p["ts"] <= uu[cc[k + 1] - 1])).values
        if tr.sum() < 30000 or te.sum() < 3000: continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr], yy[tr]), num_boost_round=250)
        oof[te] = m.predict(X[te])
    mk = np.isfinite(oof)
    d = pd.DataFrame({"sym": sa[mk], "y": yy[mk], "p": oof[mk]})
    wa = [roc_auc_score(gg.y, gg.p) for _, gg in d.groupby("sym") if gg.y.nunique() == 2 and len(gg) >= 1500]
    t1 = d.y[d.p >= d.p.quantile(0.99)].mean(); t05 = d.y[d.p >= d.p.quantile(0.995)].mean()
    print(f"[{tag}] feats={len(cols)} top1%prec={t1:.4f} top0.5%prec={t05:.4f} "
          f"pooledAUC={roc_auc_score(d.y,d.p):.4f} withinAUC={np.mean(wa):.4f}", flush=True)

run(PARS, "parsimonious (champion)")
run(PARS + SEC, "pars + sector-contagion")
# meme-only subset (contagion most plausible there)
print("\n-- meme subset only --", flush=True)
mm = p["sect"] == "meme"
def run_sub(cols, tag, mask):
    pp = p[mask].reset_index(drop=True)
    yy = pp["y"].values; sa = pp["sym"].values; bb = yy.mean()
    X = pp[cols].values.astype(np.float32); oof = np.full(len(pp), np.nan)
    u2 = np.sort(pp["ts"].unique()); c2 = [int(len(u2) * k / (nf + 1)) for k in range(1, nf + 2)]
    for k in range(nf):
        tr = (pp["ts"] < (u2[c2[k]] - emb)).values
        te = ((pp["ts"] >= u2[c2[k]]) & (pp["ts"] <= u2[c2[k + 1] - 1])).values
        if tr.sum() < 5000 or te.sum() < 1000: continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31,
                           min_data_in_leaf=100, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - bb) / bb),
                      lgb.Dataset(X[tr], yy[tr]), num_boost_round=200)
        oof[te] = m.predict(X[te])
    mk = np.isfinite(oof); d = pd.DataFrame({"y": yy[mk], "p": oof[mk]})
    t1 = d.y[d.p >= d.p.quantile(0.99)].mean()
    print(f"[{tag}] n={mk.sum()} base={d.y.mean():.4f} top1%prec={t1:.4f} pooledAUC={roc_auc_score(d.y,d.p):.4f}", flush=True)
run_sub(PARS, "meme: parsimonious", mm)
run_sub(PARS + SEC, "meme: pars + sector-contagion", mm)
