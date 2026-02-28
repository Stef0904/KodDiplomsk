from __future__ import annotations

import os
from pathlib import Path
import matplotlib

# Headless-safe backend (bez GUI)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def save_lineplot_actual_vs_pred(df_plot: pd.DataFrame, out_path: str, title: str):
    """Čuva grafikon: stvarno vs predikcija."""
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

    plt.figure()
    plt.plot(df_plot["date"], df_plot["actual"], label="Stvarno")
    plt.plot(df_plot["date"], df_plot["pred"], label="Predikcija")
    plt.xticks(rotation=45)
    plt.title(title)
    plt.xlabel("Datum")
    plt.ylabel("Vrijednost")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_residual_plot(df_plot: pd.DataFrame, out_path: str, title: str):
    Path(os.path.dirname(out_path)).mkdir(parents=True, exist_ok=True)

    residuals = df_plot["actual"] - df_plot["pred"]
    plt.figure()
    plt.plot(df_plot["date"], residuals, label="Greška (actual - pred)")
    plt.axhline(0)
    plt.xticks(rotation=45)
    plt.title(title)
    plt.xlabel("Datum")
    plt.ylabel("Greška")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()
