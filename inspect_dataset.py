import pandas as pd

DATASET_PATH = (
    "data/datasets/MachineLearningCVE/"
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH, low_memory=False)

print("\n========== DATASET INFORMATION ==========")

print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n========== COLUMN NAMES ==========")

for index, column in enumerate(df.columns):
    print(index + 1, repr(column))

print("\n========== LABEL DISTRIBUTION ==========")

print(df[" Label"].value_counts(dropna=False))

print("\n========== MISSING VALUES ==========")

print("Total missing values:", df.isna().sum().sum())

print("\n========== INFINITE VALUES ==========")

numeric_df = df.select_dtypes(include="number")

print(
    "Total infinite values:",
    (numeric_df == float("inf")).sum().sum()
    + (numeric_df == float("-inf")).sum().sum()
)

print("\n========== FIRST FIVE ROWS ==========")

print(df.head())
