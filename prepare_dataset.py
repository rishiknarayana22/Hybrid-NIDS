import numpy as np
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(
    "data/datasets/MachineLearningCVE/"
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)

OUTPUT_PATH = Path(
    "data/processed/portscan_cleaned.csv"
)

print("Loading original dataset...")

df = pd.read_csv(INPUT_PATH, low_memory=False)

# Clean column names
df.columns = df.columns.str.strip()

original_rows = len(df)
original_columns = len(df.columns)

# Remove constant columns
constant_columns = [
    column
    for column in df.columns
    if column != "Label"
    and df[column].nunique(dropna=False) <= 1
]

df = df.drop(columns=constant_columns)

# Remove one column from each identical pair
duplicate_columns = [
    "Subflow Fwd Packets",
    "Subflow Bwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Bytes",
    "Avg Fwd Segment Size",
    "Fwd PSH Flags",
    "Fwd Header Length.1",
    "ECE Flag Count",
]

df = df.drop(columns=duplicate_columns)

# Replace infinite values with NaN
df = df.replace([np.inf, -np.inf], np.nan)

# Remove rows containing missing values
before_cleaning = len(df)

df = df.dropna().copy()

removed_rows = before_cleaning - len(df)

# Save cleaned dataset
OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_PATH, index=False)

print("\n========== CLEANING SUMMARY ==========")

print("Original rows:", original_rows)
print("Original columns:", original_columns)

print("Constant columns removed:", len(constant_columns))
print("Identical columns removed:", len(duplicate_columns))

print("Rows removed:", removed_rows)
print("Cleaned rows:", len(df))
print("Cleaned columns:", len(df.columns))

print("\n========== FINAL LABEL DISTRIBUTION ==========")

print(df["Label"].value_counts())

print("\nSaved cleaned dataset to:", OUTPUT_PATH)
