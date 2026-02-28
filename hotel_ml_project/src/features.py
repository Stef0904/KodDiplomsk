from __future__ import annotations

import numpy as np
import pandas as pd


def add_time_features(
    df: pd.DataFrame,
    *,
    fourier_order: int = 2,
) -> pd.DataFrame:
    """Dodaje vremenske feature-e bez autoregresivnih (lag) varijabli.

    Ideja ("B" varijanta): akademski najčistije modelovanje sezonalnosti i trenda,
    bez direktnog korišćenja prošlih vrijednosti ciljne varijable.

    Feature-i:
    - t: redni broj mjeseca (trend)
    - month_sin/month_cos: ciklično kodiranje mjeseca (osnovna sezonalnost)
    - Fourier sin/cos termini reda 2..N (fini sezonski oblik)
    """
    out = df.copy()

    # Redni broj mjeseca (trend)
    out = out.sort_values("date").reset_index(drop=True)
    out["t"] = np.arange(len(out), dtype=float)

    # Sezonalno kodiranje mjeseca (1..12)
    m = out["month_num"].astype(int)
    out["month_sin"] = np.sin(2 * np.pi * m / 12.0)
    out["month_cos"] = np.cos(2 * np.pi * m / 12.0)

    # Fourier termini (k=2..fourier_order)
    for k in range(2, int(fourier_order) + 1):
        out[f"month_sin_{k}"] = np.sin(2 * np.pi * k * m / 12.0)
        out[f"month_cos_{k}"] = np.cos(2 * np.pi * k * m / 12.0)

    return out


def get_feature_columns(*, fourier_order: int = 2) -> list[str]:
    """Centralno mjesto gdje definišemo koje feature-e koristi model."""
    cols = ["Godina", "month_num", "t", "month_sin", "month_cos"]
    for k in range(2, int(fourier_order) + 1):
        cols += [f"month_sin_{k}", f"month_cos_{k}"]
    return cols


def build_model_table(
    df: pd.DataFrame,
    target_col: str,
    *,
    fourier_order: int = 2,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Kreira X i y spremne za trening (bez lagova)."""
    df2 = add_time_features(df, fourier_order=fourier_order)

    feature_cols = get_feature_columns(fourier_order=fourier_order)
    df2 = df2.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    X = df2[feature_cols].copy()
    y = df2[target_col].copy()
    return X, y, df2


def build_features_for_prediction(
    df: pd.DataFrame,
    *,
    fourier_order: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kreira X za predikciju.

    Za "B" varijantu ne zahtijevamo target vrijednost ni istoriju cilja.
    Dovoljno je da postoji godina/mjesec (date) za svaki red.
    """
    df2 = add_time_features(df, fourier_order=fourier_order)
    feature_cols = get_feature_columns(fourier_order=fourier_order)
    df2_feat = df2.dropna(subset=feature_cols).reset_index(drop=True)
    X = df2_feat[feature_cols].copy()
    return X, df2_feat
