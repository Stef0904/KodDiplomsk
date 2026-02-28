from __future__ import annotations

import argparse
from pathlib import Path
import json

import joblib
import pandas as pd

from .data import load_monthly_excel
from .features import build_features_for_prediction

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "DAtasetHotel.xlsx"
MODEL_DIR = PROJECT_ROOT / "models"
OUT_DIR = PROJECT_ROOT / "reports"


def main(
    target: str,
    excel_path: str | None = None,
    mode: str = "auto",
):
    """
    Učitaj snimljen najbolji model i napravi predikciju.
    """

    excel_path = excel_path or str(DATA_PATH)

    model_path = MODEL_DIR / f"best_model_{target}.joblib"
    meta_path = MODEL_DIR / f"best_model_{target}_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Ne postoji snimljen model: {model_path}.\n"
            f"Prvo pokreni trening: python -m src.train --target \"{target}\""
        )

    model = joblib.load(model_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    df = load_monthly_excel(excel_path)

    fourier_order = int(meta.get("fourier_order", 2))

    # Feature-i (samo vremenski)
    X_all, df_feat = build_features_for_prediction(df, fourier_order=fourier_order)

    # Uzimamo posljednji red za predikciju
    row_idx = -1

    X_row = X_all.iloc[[row_idx]]

    # --- PREDIKCIJA BROJA NOĆENJA ---
    pred = float(model.predict(X_row)[0])
    pred_date = df_feat["date"].iloc[row_idx]

    # --- MENADŽERSKI UNOS ADR ---
    adr_input = float(input("Unesite prosječnu cijenu noćenja (ADR): "))

    # --- IZRAČUN PRIHODA ---
    revenue = pred * adr_input

    # --- ISPIS ---
    out_text = (
        f"Predikcija za target='{target}'\n"
        f"Datum: {pred_date}\n"
        f"Model: {meta.get('best_model', 'unknown')}\n"
        f"Predviđen broj noćenja: {pred:,.2f}\n"
        f"Uneseni ADR: {adr_input:,.2f}\n"
        f"Prognozirani prihod: {revenue:,.2f}\n"
    )

    print("\n" + out_text)

    # --- ČUVANJE FAJLOVA ---
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    out_path = OUT_DIR / f"prediction_{target}.txt"
    out_path.write_text(out_text, encoding="utf-8")

    out_csv = OUT_DIR / f"prediction_{target}.csv"
    pd.DataFrame([{
        "date": pred_date,
        "target": target,
        "predicted_nights": pred,
        "adr_input": adr_input,
        "predicted_revenue": revenue,
        "model": meta.get("best_model", "unknown"),
    }]).to_csv(out_csv, index=False, encoding="utf-8")

    print(f"Sačuvano: {out_path}")
    print(f"Sačuvano: {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="Broj nocenja", help="Ciljna varijabla (kolona iz Excel-a)")
    parser.add_argument("--excel", default=None, help="Putanja do Excel fajla (opciono)")
    parser.add_argument("--mode", default="auto", help="Način rada (nije presudan u ovoj verziji)")
    args = parser.parse_args()

    main(target=args.target, excel_path=args.excel, mode=args.mode)


