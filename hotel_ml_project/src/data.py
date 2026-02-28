from __future__ import annotations

import pandas as pd


SHEET_NAME = "finalni_mjesecni_podaci"


MONTH_MAP = {
    "January": 1, "Jan": 1,
    "February": 2, "Feb": 2,
    "March": 3, "Mar": 3,
    "April": 4, "Apr": 4,
    "May": 5,
    "June": 6, "Jun": 6,
    "July": 7, "Jul": 7,
    "August": 8, "Aug": 8,
    "September": 9, "Sep": 9,
    "October": 10, "Oct": 10,
    "November": 11, "Nov": 11,
    "December": 12, "Dec": 12,
}


def load_monthly_excel(path: str) -> pd.DataFrame:
    """Učitava mjesečni skup podataka iz Excela i vraća DataFrame.

    Očekivane kolone:
    - Godina
    - Mjesec (tekst: January/Feb/... ili skraćeno)
    - Broj nocenja
    - Prosjecna cijena nocenja (ADR)
    - Ukupan prihod
    """
    df = pd.read_excel(path, sheet_name=SHEET_NAME, engine="openpyxl")

    # Normalizacija kolona iz razloga potencijalnog viska razmaka
    df.columns = [c.strip() for c in df.columns]

    # pretvaranje mjeseca u broj da bismo mogli krenuti sa treniranjem 
    df["Mjesec"] = df["Mjesec"].astype(str).str.strip()
    df["month_num"] = df["Mjesec"].map(MONTH_MAP)

    if df["month_num"].isna().any():
        bad = df.loc[df["month_num"].isna(), "Mjesec"].unique().tolist()
        raise ValueError(f"Neprepoznat mjesec u koloni 'Mjesec': {bad}")

    # Kreiranje datuma, npr prvog u mjesecu
    df["date"] = pd.to_datetime(
        dict(year=df["Godina"].astype(int), month=df["month_num"].astype(int), day=1)
    )

    df = df.sort_values("date").reset_index(drop=True)
    return df
