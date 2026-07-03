"""Train the production parsimonious model from the local panel and persist to
live_state/ (model + features + fixed score threshold). Run weekly.

For self-containment the panel is built from the klines store; here we reuse the
already-built research panel (identical feature formulas, parity-verified).
"""
import os, sys, datetime
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from live.config import CFG
from live.domain import model as M
from live.domain.features import FEATURES

DATA = os.path.join(os.path.dirname(__file__), "..", "data")


def main():
    panel = pd.read_pickle(os.path.join(DATA, f"panel_{CFG.tf}_H{CFG.horizon_bars}.pkl.gz"))
    X = panel[FEATURES].values.astype(np.float32)
    y = panel["y"].values
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    X, y = X[ok], y[ok]
    base = y.mean()
    mdl = M.train(X, y, base)
    scores = mdl.predict(X)
    thr = M.fit_threshold(scores, CFG.score_quantile)
    ver = datetime.date.today().isoformat()
    M.save(mdl, FEATURES, thr, ver)
    print(f"trained version={ver} rows={len(y)} base={base:.4f} "
          f"threshold(q{CFG.score_quantile})={thr:.4f} -> live_state/")


if __name__ == "__main__":
    main()
