import joblib
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

MODEL_PATH = Path("models/best_model_Broj nocenja.joblib")
model = joblib.load(MODEL_PATH)

# Ako je pipeline, uzmi zadnji estimator
est = model
if hasattr(model, "named_steps"):
    # probaj standardno ime
    if "model" in model.named_steps:
        est = model.named_steps["model"]
    else:
        # uzmi posljednji korak
        est = list(model.named_steps.values())[-1]

if not hasattr(est, "feature_importances_"):
    raise ValueError(f"Učitani estimator nije RandomForest. Tip: {type(est)}")

importances = est.feature_importances_

# feature imena: ako pipeline ima feature_names_in_
if hasattr(model, "feature_names_in_"):
    feature_names = model.feature_names_in_
elif hasattr(est, "feature_names_in_"):
    feature_names = est.feature_names_in_
else:
    feature_names = [f"x{i}" for i in range(len(importances))]

fi = pd.DataFrame({"Feature": feature_names, "Importance": importances}).sort_values("Importance")

out_dir = Path("reports/figures")
out_dir.mkdir(parents=True, exist_ok=True)

plt.figure(figsize=(8,6))
plt.barh(fi["Feature"], fi["Importance"])
plt.title("Feature Importance - Random Forest")
plt.xlabel("Relativna važnost")
plt.tight_layout()
plt.savefig(out_dir / "feature_importance.png", dpi=200)
plt.close()

print("Sačuvano: reports/figures/feature_importance.png")
