from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    eps = 1e-9
    return float(np.mean(np.abs((y_true - y_pred) / (y_true + eps))) * 100.0)


def evaluate_regression(y_true, y_pred) -> dict:
    """Vraća standardne metrike za regresiju."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_%": float(mape(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def walk_forward_predictions(model, X, y, *, min_train_size: int = 12):
    """Expanding-window (walk-forward) predikcije za vremensku seriju.

    Treniramo na [0:i), predviđamo tačku i (1-korak unaprijed), pa i++.

    Vraća:
    - y_true: stvarne vrijednosti od min_train_size pa do kraja
    - y_pred: odgovarajuće predikcije
    - idx: indeksi predviđenih redova
    """
    if len(X) != len(y):
        raise ValueError("X i y moraju imati isti broj redova")

    preds = []
    trues = []
    idxs = []

    for i in range(int(min_train_size), len(X)):
        X_train, y_train = X.iloc[:i], y.iloc[:i]
        X_test = X.iloc[i:i+1]

        model.fit(X_train, y_train)
        p = float(model.predict(X_test)[0])

        preds.append(p)
        trues.append(float(y.iloc[i]))
        idxs.append(i)

    return np.array(trues), np.array(preds), np.array(idxs)
