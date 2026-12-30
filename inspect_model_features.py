
import joblib

MODEL_PATH = "models/random_forest_multiclass_v2.joblib"

print("Loading V2 model...")

model = joblib.load(MODEL_PATH)

print("\n========== MODEL FEATURE REQUIREMENTS ==========")

print("Total features:", len(model.feature_names_in_))

for number, feature in enumerate(model.feature_names_in_, start=1):
    print(f"{number:02d}. {feature}")

print("\nExpected classes:")
print(model.classes_)
