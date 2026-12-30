import numpy as np
import pandas as pd

DATASET_PATH = (
    "data/datasets/MachineLearningCVE/"
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH, low_memory=False)

# Remove unnecessary whitespace from column names
df.columns = df.columns.str.strip()

print("\n========== MISSING VALUES BY COLUMN ==========")

missing = df.isna().sum()
print(missing[missing > 0])

print("\n========== INFINITE VALUES BY COLUMN ==========")

numeric_df = df.select_dtypes(include="number")

infinite = pd.Series(
    np.isinf(numeric_df).sum(),
    index=numeric_df.columns
)

print(infinite[infinite > 0])

print("\n========== DUPLICATE COLUMN CHECK ==========")

columns = list(df.columns)

for i in range(len(columns)):
    for j in range(i + 1, len(columns)):

        if columns[i] == columns[j]:
            print("Duplicate column names:", columns[i])

        elif df[columns[i]].equals(df[columns[j]]):
            print(
                "Identical columns:",
                columns[i],
                "and",
                columns[j]
            )

print("\n========== DUPLICATE ROWS ==========")

print("Duplicate rows:", df.duplicated().sum())

print("\n========== LABEL DISTRIBUTION ==========")

print(df["Label"].value_counts())

print("\n========== DATA TYPES ==========")

print(df.dtypes.value_counts())
# 6. Analyse rows containing missing or infinite values
print("\n========== INVALID ROW ANALYSIS ==========")

numeric_df = df.select_dtypes(include="number")

invalid_mask = (
    df.isna().any(axis=1)
    | numeric_df.isin([float("inf"), float("-inf")]).any(axis=1)
)

print("Rows with missing or infinite values:", invalid_mask.sum())
print("Percentage of dataset:", round(invalid_mask.mean() * 100, 4), "%")

print("\nInvalid rows by label:")
print(df.loc[invalid_mask, "Label"].value_counts())

print("\nValid rows by label:")
print(df.loc[~invalid_mask, "Label"].value_counts())
