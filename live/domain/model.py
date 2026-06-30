"""Model serving: train / persist / load / score the parsimonious LightGBM.

Self-contained (no pair_trades import). Trains on the local panel built from
the live klines store. Score threshold is fixed from the training distribution
so live selection matches research (top score_quantile).
"""
from __future__ import annotations
import os, json
import numpy as np
import pandas as pd

STATE = os.path.join(os.path.dirname(__file__), "..", "..", "live_state")


def train(X: np.ndarray, y: np.ndarray, base_rate: float, num_round: int = 250):
    import lightgbm as lgb
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63,
                  min_data_in_leaf=200, feature_fraction=0.7, bagging_fraction=0.7,
                  bagging_freq=1, verbose=-1,
                  scale_pos_weight=(1 - base_rate) / max(base_rate, 1e-6))
    return lgb.train(params, lgb.Dataset(X, y), num_boost_round=num_round)


def save(model, features, threshold: float, version: str):
    os.makedirs(STATE, exist_ok=True)
    model.save_model(os.path.join(STATE, f"model_{version}.txt"))
    meta = {"features": features, "threshold": threshold, "version": version}
    json.dump(meta, open(os.path.join(STATE, "model_meta.json"), "w"))
    json.dump(meta, open(os.path.join(STATE, f"model_meta_{version}.json"), "w"))


def load():
    import lightgbm as lgb
    meta = json.load(open(os.path.join(STATE, "model_meta.json")))
    mdl = lgb.Booster(model_file=os.path.join(STATE, f"model_{meta['version']}.txt"))
    return mdl, meta["features"], float(meta["threshold"])


def fit_threshold(scores: np.ndarray, quantile: float) -> float:
    return float(np.quantile(scores[np.isfinite(scores)], quantile))


def score_row(model, feat_row: np.ndarray) -> float:
    return float(model.predict(feat_row.reshape(1, -1))[0])
