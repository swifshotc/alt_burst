"""H-F: sequence deep learning (GRU / dilated CNN) on raw 168h OHLCV windows.
Question: can a sequence model extract timing structure that hand features +
LightGBM (champion top1%prec=0.4351 withinAUC=0.6988) cannot?
Same 5-fold expanding walk-forward as xs_signal.py; run in chaos venv
(torch 2.10 cu130). Saves OOF -> data/oof_seq_1h_H48.npy for ensembling.
"""
import os, sys, warnings
import numpy as np, pandas as pd
import torch, torch.nn as nn
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))
import dutil
DATA = os.path.join(os.path.dirname(__file__), "..", "data")
H, L, NF = 48, 168, 5
dev = "cuda"
torch.manual_seed(0); np.random.seed(0)

p = pd.read_pickle(os.path.join(DATA, f"panel_1h_H{H}.pkl.gz"))[["ts", "sym", "y"]]
p = p.sort_values("ts").reset_index(drop=True)
print(f"panel rows={len(p)} base={p['y'].mean():.4f}", flush=True)

# --- per-symbol causal per-bar features ---
feats, pos = {}, {}
for s in p["sym"].unique():
    df = dutil.klines(s, "1h")
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    f = np.stack([
        np.log(c / c.shift(1)).clip(-0.5, 0.5).fillna(0).values,
        ((h - l) / c).clip(0, 0.5).fillna(0).values,
        ((c - l) / (h - l + 1e-12)).fillna(0.5).values,
        np.log1p(v / (v.rolling(336, min_periods=24).median() + 1e-9)).clip(0, 5).fillna(0).values,
        np.log(h / h.rolling(168, min_periods=24).max()).clip(-2, 0).fillna(0).values,
    ], axis=1).astype(np.float32)
    feats[s] = f
    pos[s] = pd.Series(np.arange(len(df)), index=df.index)

# map panel rows -> (symbol array offset, bar idx)
sym_list = sorted(feats)
sym_id = {s: i for i, s in enumerate(sym_list)}
offs = np.zeros(len(sym_list) + 1, dtype=np.int64)
for i, s in enumerate(sym_list):
    offs[i + 1] = offs[i] + len(feats[s])
big = np.concatenate([feats[s] for s in sym_list], axis=0)
print(f"big={big.shape}", flush=True)

bar_idx = np.full(len(p), -1, dtype=np.int64)
for s, g in p.groupby("sym"):
    bi = pos[s].reindex(g["ts"]).values
    ok = np.isfinite(bi)
    bar_idx[g.index[ok]] = bi[ok].astype(np.int64) + offs[sym_id[s]]
valid = (bar_idx - np.array([offs[sym_id[s]] for s in p["sym"]])) >= L - 1
valid &= bar_idx >= 0
print(f"valid rows={valid.sum()}", flush=True)

bigT = torch.from_numpy(big)  # cpu pinned gather source
win_off = torch.arange(-(L - 1), 1)


def gather(idx_np, bs=2048):
    for k in range(0, len(idx_np), bs):
        ii = torch.from_numpy(idx_np[k:k + bs]).unsqueeze(1) + win_off
        yield bigT[ii].to(dev, non_blocking=True)


class GRUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(NF, 64, num_layers=1, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        o, _ = self.gru(x)
        return self.head(o[:, -1]).squeeze(-1)


def auc_np(y, s):
    r = pd.Series(s).rank().values
    n1 = y.sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


yy = p["y"].values.astype(np.float32)
ts = p["ts"].values
uu = np.sort(p["ts"].unique()); nf = 5
cc = [int(len(uu) * k / (nf + 1)) for k in range(1, nf + 2)]
emb = pd.Timedelta(hours=H)
oof = np.full(len(p), np.nan, dtype=np.float32)

for k in range(nf):
    tr = (p["ts"] < (uu[cc[k]] - emb)).values & valid
    te = ((p["ts"] >= uu[cc[k]]) & (p["ts"] <= uu[cc[k + 1] - 1])).values & valid
    if tr.sum() < 30000 or te.sum() < 3000:
        continue
    tri = np.where(tr)[0]
    posi = tri[yy[tri] == 1]
    negi = tri[yy[tri] == 0]
    negi = np.random.choice(negi, size=min(len(negi), len(posi) * 5), replace=False)
    tri = np.concatenate([posi, negi])
    model = GRUNet().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    lossf = nn.BCEWithLogitsLoss()
    for ep in range(4):
        np.random.shuffle(tri)
        tot = 0.0; nb = 0
        yt = torch.from_numpy(yy[tri])
        b0 = 0
        for xb in gather(bar_idx[tri]):
            ybat = yt[b0:b0 + len(xb)].to(dev); b0 += len(xb)
            opt.zero_grad()
            out = model(xb)
            loss = lossf(out, ybat)
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        print(f"fold{k} ep{ep} loss={tot/nb:.4f}", flush=True)
    model.eval()
    tei = np.where(te)[0]
    preds = []
    with torch.no_grad():
        for xb in gather(bar_idx[tei], bs=8192):
            preds.append(torch.sigmoid(model(xb)).cpu().numpy())
    oof[tei] = np.concatenate(preds)
    print(f"fold{k} test n={len(tei)} done", flush=True)

np.save(os.path.join(DATA, f"oof_seq_1h_H{H}.npy"), oof)
mk = np.isfinite(oof)
df = pd.DataFrame({"sym": p["sym"].values[mk], "y": yy[mk], "p": oof[mk]})
wa = [auc_np(g.y.values, g.p.values) for _, g in df.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
line = ""
for q, lab in [(0.99, "top1%"), (0.995, "top0.5%")]:
    s = df.p >= df.p.quantile(q)
    line += f" {lab}prec={df.y[s].mean():.4f}"
print(f"[GRU seq] n={mk.sum()}{line} pooledAUC={auc_np(df.y.values,df.p.values):.4f} "
      f"withinAUC={np.mean(wa):.4f} base={df.y.mean():.4f}", flush=True)

# ensemble with champion (rank-average) on overlap
champ = np.load(os.path.join(DATA, "oof_pars_1h_H48.npy"))
both = mk & np.isfinite(champ)
d2 = pd.DataFrame({"sym": p["sym"].values[both], "y": yy[both],
                   "a": pd.Series(champ[both]).rank(pct=True).values,
                   "b": pd.Series(oof[both]).rank(pct=True).values})
for wgt in (0.0, 0.25, 0.5):
    d2["p"] = (1 - wgt) * d2["a"] + wgt * d2["b"]
    s = d2.p >= d2.p.quantile(0.99)
    wa2 = [auc_np(g.y.values, g.p.values) for _, g in d2.groupby("sym") if g.y.nunique() == 2 and len(g) >= 1500]
    print(f"[ens w={wgt}] top1%prec={d2.y[s].mean():.4f} withinAUC={np.mean(wa2):.4f}", flush=True)
