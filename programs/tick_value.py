"""Does finer-grained (intra-hour) data add signal for the 48h burst target?

Proxy test for tick value: build intra-hour microstructure features from 5m
klines (volume spikes, last-5m impulse, up-bar fraction, range expansion) and
test their INCREMENTAL value over the parsimonious hourly model.
If 5m intra-hour structure doesn't help, tick (finer still) won't help the
48h signal either. Run on the 96 symbols that have 5m data.
"""
import os, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
import dutil
warnings.filterwarnings("ignore")
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H = 48
PARS = ["rv_s", "rv_ratio", "rv_pctl", "range_pctl", "bbw", "bbw_pctl",
        "vlm_z", "vlm_ratio", "vlm_pctl", "to_pctl", "to_trend",
        "mom_3", "mom_6", "mom_12", "mom_24", "mom_72", "mom_168",
        "mom_accel", "donch_pos", "dist_hi168", "near_breakout"]


def intrahour_5m(sym):
    """Hourly-indexed intra-hour features from 5m bars (causal: bar t uses the
    12 5m bars opening within [t, t+1h), all known by hourly close of bar t)."""
    try:
        d = dutil.klines(sym, "5m")
    except Exception:
        return None
    if len(d) < 5000:
        return None
    lr = np.log(d["close"]).diff()
    g = d.assign(hr=d.index.floor("1h")).groupby("hr")
    f = pd.DataFrame(index=g.size().index)
    vmean = d["volume"].rolling(288, min_periods=96).mean()      # ~1d 5m mean
    f["i5_vspike"] = g["volume"].max() / (g.apply(lambda x: vmean.reindex(x.index).mean()) + 1e-9)
    f["i5_lastimp"] = g.apply(lambda x: lr.reindex(x.index).iloc[-1] if len(x) else np.nan)
    f["i5_maxup"] = g.apply(lambda x: lr.reindex(x.index).max())
    f["i5_upfrac"] = g.apply(lambda x: (lr.reindex(x.index) > 0).mean())
    rng = (d["high"] - d["low"]) / d["close"]
    f["i5_rngmax"] = g.apply(lambda x: rng.reindex(x.index).max())
    f["sym"] = sym
    return f.reset_index().rename(columns={"hr": "ts"})


# build intra-hour panel for symbols with 5m data
syms5 = dutil.symbols("5m")
parts = []
for s in syms5:
    fi = intrahour_5m(s)
    if fi is not None:
        parts.append(fi)
ih = pd.concat(parts, ignore_index=True)
I5 = [c for c in ih.columns if c.startswith("i5_")]
print(f"intra-hour 5m features built for {ih['sym'].nunique()} symbols, rows={len(ih)}")

# merge onto hourly parsimonious panel
p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz"))
p = p.merge(ih, on=["ts", "sym"], how="inner").sort_values("ts").reset_index(drop=True)
y = p["y"].values; base = y.mean(); syms = p["sym"].values
print(f"merged panel rows={len(p)} syms={p['sym'].nunique()} base={base:.4f}")

ut = np.sort(p["ts"].unique()); nf = 5
ci = [int(len(ut) * k / (nf + 1)) for k in range(1, nf + 2)]
emb = pd.Timedelta(hours=H)


def run(cols, tag):
    X = p[cols].values.astype(np.float32)
    oof = np.full(len(p), np.nan)
    for k in range(nf):
        tr = p["ts"] < (ut[ci[k]] - emb)
        te = (p["ts"] >= ut[ci[k]]) & (p["ts"] <= ut[ci[k + 1] - 1])
        if tr.sum() < 50000 or te.sum() < 5000:
            continue
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=63,
                           min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                           bagging_freq=1, verbose=-1, scale_pos_weight=(1 - base) / base),
                      lgb.Dataset(X[tr.values], y[tr.values]), num_boost_round=250)
        oof[te.values] = m.predict(X[te.values])
    mk = np.isfinite(oof)
    df = pd.DataFrame({"sym": syms[mk], "y": y[mk], "p": oof[mk]})
    wa = [roc_auc_score(g.y, g.p) for _, g in df.groupby("sym")
          if g.y.nunique() == 2 and len(g) >= 2000]
    s = df.p >= df.p.quantile(0.99)
    print(f"[{tag}] feats={len(cols)} pooledAUC={roc_auc_score(df.y,df.p):.4f} "
          f"withinAUC={np.mean(wa):.4f} top1%prec={df.y[s].mean():.4f}")


run(PARS, "parsimonious (hourly only)")
run(PARS + I5, "parsimonious + 5m intra-hour")
run(I5, "5m intra-hour ONLY")
