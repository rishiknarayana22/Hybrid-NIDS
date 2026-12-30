from pathlib import Path
import pandas as pd

DATASET_DIR = Path("data/datasets/MachineLearningCVE")

for file_path in sorted(DATASET_DIR.glob("*.csv")):

    print("\n" + "=" * 65)
    print(file_path.name)
    print("=" * 65)

    labels = pd.read_csv(
        file_path,
        usecols=[" Label"],
        low_memory=False
    )

    print(
        labels[" Label"]
        .astype(str)
        .str.strip()
        .value_counts()
        .to_string()
    )
