from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
import os

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

from .data import load_monthly_excel
from .evaluate import evaluate_regression, walk_forward_predictions
from .features import build_model_table, get_feature_columns
from .models import build_models
from .plots import save_lineplot_actual_vs_pred, save_residual_plot


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "DAtasetHotel.xlsx"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
OUT_DIR = PROJECT_ROOT / "reports"
MODEL_DIR = PROJECT_ROOT / "models"


def _tune_model(
    name: str,
    pipeline,
    X_train,
    y_train,
    *,
    n_splits: int = 4,
    random_state: int = 42,
):
    """Hiperparametar tuning sa TimeSeriesSplit i gdje ne miješam vremena."""
    # Param gridovi su mali jer dataset ima samo ~26 tačaka.
    if name == "LinearRegression":
        return pipeline, {}

    if name == "SVR":
        param_grid = {
            "model__C": [1.0, 10.0, 100.0],
            "model__epsilon": [0.05, 0.1, 0.2],
            "model__gamma": ["scale", "auto"],
        }
    elif name == "RandomForest":
        param_grid = {
            "model__n_estimators": [200, 500],
            "model__max_depth": [None, 6, 10],
            "model__min_samples_leaf": [1, 2, 4],
        }
    else:
        param_grid = {}

    tscv = TimeSeriesSplit(n_splits=n_splits)
    gs = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        # n_jobs=-1 može praviti probleme na nekim sistemima, na primjer kod loky procesa 
        # Dataset je mali, pa je n_jobs=1 dovoljno da bismo ostvarili stabilne i pouzdane rezultate
        n_jobs=1,
    )
    gs.fit(X_train, y_train)
    best = gs.best_estimator_
    best_params = gs.best_params_ or {}
    return best, best_params


def main(
    target: str,
    *,
    fourier_order: int = 2,
    test_size: int = 12,
    min_train_size_wf: int = 12,
    random_state: int = 42,
):
    """Trening + tuning + evaluacija (akademski "B" pristup: bez lagova).

    - Feature-i: trend + sezonalnost (sin/cos + Fourier)
    - Evaluacija:
        (1) finalni hronološki holdout (poslednjih `test_size` mjeseci)
        (2) walk-forward (expanding window) metrika na cijeloj seriji
    - Izbor najboljeg modela: najmanji RMSE na holdout testu
    """

    # ucitavanje koda
    df = load_monthly_excel(str(DATA_PATH))
    if target not in df.columns:
        raise ValueError(f"Target '{target}' ne postoji. Dostupno: {df.columns.tolist()}")

    # Feature engineering
    X, y, df_model = build_model_table(df, target_col=target, fourier_order=fourier_order)

    if len(df_model) <= test_size + 6:
        raise ValueError(
            "Dataset je prekratak za stabilnu evaluaciju. "
            "Smanji test_size ili obezbijedi dužu seriju."
        )

    # 3) Time split: posljednjih `test_size` mjeseci je test u nasem slucaju
    split_idx = len(df_model) - int(test_size)
    X_train, y_train = X.iloc[:split_idx], y.iloc[:split_idx]
    X_test, y_test = X.iloc[split_idx:], y.iloc[split_idx:]
    dates_test = df_model["date"].iloc[split_idx:]

    skip_plots = os.environ.get("SKIP_PLOTS", "0") == "1"
    skip_code_images = os.environ.get("SKIP_CODE_IMAGES", "0") == "1"

    # 4) Modeli i tjuning
    models = build_models(random_state=random_state)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    tuned_store = {}

    for name, spec in models.items():
        best_est, best_params = _tune_model(
            name,
            spec.pipeline,
            X_train,
            y_train,
            n_splits=4,
            random_state=random_state,
        )
        tuned_store[name] = {"best_params": best_params}

        # Fit na train, evaluate na holdout test
        best_est.fit(X_train, y_train)
        pred = best_est.predict(X_test)
        metrics = evaluate_regression(y_test, pred)
        metrics["Model"] = name
        metrics["Tuned"] = True if best_params else False
        results.append(metrics)

        # Walk-forward metrika (na cijeloj seriji, sa istim hiperparametrima)
        y_true_wf, y_pred_wf, idxs = walk_forward_predictions(
            best_est,
            X,
            y,
            min_train_size=min_train_size_wf,
        )
        wf_metrics = evaluate_regression(y_true_wf, y_pred_wf)
        tuned_store[name]["walk_forward_metrics"] = wf_metrics

        if not skip_plots:
            # Grafik za holdout
            df_plot = pd.DataFrame({
                "date": dates_test.values,
                "actual": y_test.values,
                "pred": pred,
            })
            save_lineplot_actual_vs_pred(
                df_plot,
                str(FIG_DIR / f"{target}_{name}_actual_vs_pred.png"),
                title=f"{name}: Stvarno vs Predikcija ({target})",
            )
            save_residual_plot(
                df_plot,
                str(FIG_DIR / f"{target}_{name}_residuals.png"),
                title=f"{name}: Reziduali ({target})",
            )

    # 5) Rezultati + izbor najboljeg
    res_df = pd.DataFrame(results).set_index("Model").sort_values("RMSE")
    metrics_path = OUT_DIR / f"metrics_{target}.csv"
    res_df.to_csv(metrics_path, encoding="utf-8")

    best_model_name = res_df.index[0]
    best_rmse = float(res_df.iloc[0]["RMSE"])

    print("\n=== HOLDOUT REZULTATI (niži RMSE je bolji) ===")
    print(res_df)
    print(f"\nSačuvano: {metrics_path}")
    print(f"Grafikoni: {FIG_DIR}")
    print(f"\n>>> Najbolji model: {best_model_name} (RMSE={best_rmse:.4f})")

    # 6) Retrain najboljeg modela na SVIM podacima
    best_pipeline = models[best_model_name].pipeline
    # Re-tune na cijelom skupu (opciono) – ovdje koristimo već pronađene parametre sa train-a
    tuned_params = tuned_store[best_model_name]["best_params"]
    if tuned_params:
        best_pipeline.set_params(**tuned_params)
    best_pipeline.fit(X, y)

    # 7) Snimi model + metadata
    model_path = MODEL_DIR / f"best_model_{target}.joblib"
    joblib.dump(best_pipeline, model_path)

    meta = {
        "target": target,
        "feature_strategy": "B_time_only_no_lags",
        "fourier_order": int(fourier_order),
        "best_model": best_model_name,
        "selected_by": "min_RMSE_on_holdout",
        "holdout_test_size_months": int(test_size),
        "walk_forward_min_train_size": int(min_train_size_wf),
        "trained_on_rows": int(len(X)),
        "feature_columns": get_feature_columns(fourier_order=fourier_order),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "tuning": tuned_store,
        "metrics_on_holdout": res_df.loc[best_model_name].to_dict(),
        "saved_model_path": str(model_path),
    }
    meta_path = MODEL_DIR / f"best_model_{target}_metadata.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nModel snimljen: {model_path}")
    print(f"Metadata snimljena: {meta_path}")

    # 8) Pravljenje slika koda za word
    if not skip_code_images:
        from .utils_code_images import export_code_screenshots

        export_code_screenshots(project_root=str(PROJECT_ROOT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--target",
        default="Broj nocenja",
        help="Ciljna varijabla (kolona iz Excel-a)",
    )
    parser.add_argument(
        "--fourier_order",
        type=int,
        default=2,
        help="Fourier order za sezonalnost (>=1). 1 znači samo sin/cos.",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=12,
        help="Koliko poslednjih mjeseci je holdout test skup",
    )
    parser.add_argument(
        "--min_train_wf",
        type=int,
        default=12,
        help="Minimalna veličina trening prozora za walk-forward",
    )
    args = parser.parse_args()

    main(
        args.target,
        fourier_order=args.fourier_order,
        test_size=args.test_size,
        min_train_size_wf=args.min_train_wf,
    )
