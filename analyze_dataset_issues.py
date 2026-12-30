import pandas as pd

DATASET_PATH = (
    "data/datasets/MachineLearningCVE/"
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv"
)

print("Loading dataset...")

df = pd.read_csv(DATASET_PATH, low_memory=False)

# Clean column names
df.columns = df.columns.str.strip()

feature_columns = [
    column for column in df.columns
    if column != "Label"
]

features = df[feature_columns]

# 1. Find constant columns
print("\n========== CONSTANT COLUMNS ==========")

constant_columns = [
    column for column in feature_columns
    if df[column].nunique(dropna=False) <= 1
]

print("Constant column count:", len(constant_columns))

for column in constant_columns:
    print(column, ":", df[column].iloc[0])

# 2. Find identical non-constant columns
print("\n========== IDENTICAL VARIABLE COLUMNS ==========")

variable_columns = [
    column for column in feature_columns
    if column not in constant_columns
]

identical_pairs = []

for i in range(len(variable_columns)):
    for j in range(i + 1, len(variable_columns)):

        col1 = variable_columns[i]
        col2 = variable_columns[j]

        if df[col1].equals(df[col2]):
            identical_pairs.append((col1, col2))

for pair in identical_pairs:
    print(pair[0], "<==>", pair[1])

print("Identical variable pairs:", len(identical_pairs))

# 3. Check duplicate records
print("\n========== DUPLICATE RECORD ANALYSIS ==========")

print("Full duplicate rows:", df.duplicated().sum())

duplicate_features = df.duplicated(
    subset=feature_columns
)

print(
    "Duplicate feature rows:",
    duplicate_features.sum()
)

print("\nDuplicate rows by label:")

print(
    df.loc[df.duplicated(keep="first"), "Label"]
    .value_counts()
)

# 4. Check whether identical features have different labels
print("\n========== CONFLICTING LABEL CHECK ==========")

feature_hash = pd.util.hash_pandas_object(
    features,
    index=False
)

hash_labels = pd.DataFrame({
    "feature_hash": feature_hash,
    "label": df["Label"]
})

label_counts = hash_labels.groupby(
    "feature_hash"
)["label"].nunique()

conflicting_groups = label_counts[label_counts > 1]

print(
    "Feature groups with conflicting labels:",
    len(conflicting_groups)
)

print("\n========== INSPECTION COMPLETE ==========")
