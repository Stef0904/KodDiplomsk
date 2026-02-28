import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_PATH = Path("data/raw/DatasetHotel.xlsx")
SHEET_NAME = "finalni_mjesecni_podaci"
TARGET_COL = "Broj nocenja"

# Učitavanje podataka
df = pd.read_excel(DATA_PATH, sheet_name=SHEET_NAME).copy()

# pravljenje datuma iz Godina + Mjesec
# Mapiranje naziva mjeseca iz mjeseca u broj od 1-12
month_map = {
    "January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6,
    "July": 7, "August": 8, "September": 9, "October": 10, "November": 11, "December": 12,
    # Ako su mjeseci slučajno na našem jeziku:
    "Januar": 1, "Februar": 2, "Mart": 3, "April": 4, "Maj": 5, "Jun": 6,
    "Jul": 7, "Avgust": 8, "Septembar": 9, "Oktobar": 10, "Novembar": 11, "Decembar": 12,
}

df["month_num"] = df["Mjesec"].astype(str).str.strip().map(month_map)

# Napravi datum iz Godina + month_num
df["date"] = pd.to_datetime(
    dict(year=df["Godina"], month=df["month_num"], day=1),
    errors="coerce"
)

df = df.dropna(subset=["date", TARGET_COL])

# Mjesec kao broj 1-12
df["month"] = df["date"].dt.month

# Pripremi podatke za boxplot: lista od 12 listi (po mjesecu)
data_by_month = [df.loc[df["month"] == m, TARGET_COL].tolist() for m in range(1, 13)]

# Folder za izlaz
out_dir = Path("reports/figures")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "seasonality_boxplot.png"

# Crtanje
plt.figure(figsize=(10, 6))
plt.boxplot(data_by_month, labels=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
plt.title("Sezonalnost broja noćenja po mjesecima")
plt.xlabel("Mjesec")
plt.ylabel("Broj noćenja")
plt.tight_layout()

plt.savefig(out_path, dpi=200)
plt.close()

print(f"Sačuvano: {out_path.resolve()}")
