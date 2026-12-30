
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt


MODEL_PATH = Path(
    "models/random_forest_multiclass_v2.joblib"
)

CSV_PATH = Path(
    "reports/feature_importance_v2.csv"
)

CHART_PATH = Path(
    "reports/feature_importance_v2.png"
)


def main():

    print("Loading V2 model...")

    model = joblib.load(MODEL_PATH)

    feature_names = model.feature_names_in_
    importances = model.feature_importances_

    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": importances
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    print("\n========== TOP 15 FEATURES ==========")

    print(
        importance_df.head(15).to_string(index=False)
    )

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    importance_df.to_csv(
        CSV_PATH,
        index=False
    )

    # Plot top 15 features
    top_features = importance_df.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"]
    )

    plt.xlabel("Feature Importance")
    plt.ylabel("Network Feature")
    plt.title("Top 15 Important Features - Random Forest V2")

    plt.tight_layout()

    plt.savefig(
        CHART_PATH,
        dpi=300
    )

    plt.close()

    print("\nAll feature importance scores saved to:", CSV_PATH)
    print("Feature importance chart saved to:", CHART_PATH)


if __name__ == "__main__":
    main()
