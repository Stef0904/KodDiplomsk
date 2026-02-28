from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR


@dataclass
class ModelSpec:
    name: str
    pipeline: Pipeline


def build_models(random_state: int = 42) -> Dict[str, ModelSpec]:
    """Definiše 3 modela: Linear Regression, Random Forest, SVR."""
    models: Dict[str, ModelSpec] = {}

    # 1) Linear Regression
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])
    models["LinearRegression"] = ModelSpec("LinearRegression", lr)

    # 2) Random Forest (ne treba skaliranje)
    rf = Pipeline([
        ("model", RandomForestRegressor(
            n_estimators=500,
            random_state=random_state,
            max_depth=None,
            min_samples_leaf=1
        ))
    ])
    models["RandomForest"] = ModelSpec("RandomForest", rf)

    # 3) SVR
    svr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(kernel="rbf", C=100.0, gamma="scale", epsilon=0.1))
    ])
    models["SVR"] = ModelSpec("SVR", svr)

    return models


def forecast_one_step(model: Pipeline, X_train, y_train, X_test):
    """Trenira model i vraća predikcije za X_test."""
    model.fit(X_train, y_train)
    return model.predict(X_test)
