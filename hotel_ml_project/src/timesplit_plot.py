import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from pathlib import Path

N = 26  # broj mjesečnih tačaka
tscv = TimeSeriesSplit(n_splits=5)

fig, ax = plt.subplots(figsize=(10, 4))

for i, (train_idx, test_idx) in enumerate(tscv.split(np.arange(N))):
    ax.scatter(train_idx, [i]*len(train_idx), marker="s")
    ax.scatter(test_idx, [i]*len(test_idx), marker="s")

ax.set_yticks(range(5))
ax.set_yticklabels([f"Split {i+1}" for i in range(5)])
ax.set_xlabel("Vremenski indeks (mjeseci)")
ax.set_title("TimeSeriesSplit (walk-forward) validacija")
plt.tight_layout()

out_dir = Path("reports/figures")
out_dir.mkdir(parents=True, exist_ok=True)
plt.savefig(out_dir / "timeseries_split.png", dpi=200)
plt.close()

print("Sačuvano: reports/figures/timeseries_split.png")
