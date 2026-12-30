from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


MODEL_PATH = Path(
    "models/random_forest_portscan.joblib"
)

DATASET_PATH = Path(
    "data/processed/portscan_cleaned.csv"
)

REPORT_PATH = Path(
    "reports/feature_importance.csv"
)

IMAGE_PATH = Path(
    "reports/feature_importance.png"
)


print("Loading trained model...")

model = joblib.load(MODEL_PATH)

print("Loading dataset columns...")

df = pd.read_csv(DATASET_PATH, nrows=1)

feature_columns = [
    column for column in df.columns
    if column != "Label"
]

# Extract feature importance
importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

# Save all feature importance scores
REPORT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

importance_df.to_csv(
    REPORT_PATH,
    index=False
)

print("\n========== TOP 15 IMPORTANT FEATURES ==========")

print(
    importance_df.head(15).to_string(index=False)
)

# Plot top 15 features
top_features = importance_df.head(15).sort_values(
    by="Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Importance Score")
plt.ylabel("Network Flow Feature")
plt.title("Random Forest - Top 15 Feature Importances")

plt.tight_layout()

plt.savefig(IMAGE_PATH, dpi=150)

print("\nSaved feature importance CSV:", REPORT_PATH)
print("Saved feature importance chart:", IMAGE_PATH)
