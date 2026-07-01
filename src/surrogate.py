"""XGBoost surrogate of the building-energy response surface.

All three optimizers minimize predictions from this same model, so the
comparison is about *search strategy*, not about who has a better model.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from src.data import CONTEXT_COLS, zone_cols


def feature_cols(n_zones: int) -> list[str]:
    return CONTEXT_COLS + zone_cols(n_zones)


def train(df: pd.DataFrame, n_zones: int, seed: int = 0):
    X = df[feature_cols(n_zones)]
    y = df["energy_kw"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, random_state=seed)
    model = XGBRegressor(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        random_state=seed,
        n_jobs=4,
    )
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    metrics = {
        "r2": float(r2_score(y_te, pred)),
        "mae": float(mean_absolute_error(y_te, pred)),
        "n_train": int(len(X_tr)),
        "n_test": int(len(X_te)),
    }
    return model, metrics, X_te.reset_index(drop=True)
