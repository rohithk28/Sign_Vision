
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

DATA_PATH = "data/processed/asl_landmarks.csv"
MODEL_PATH = "outputs/asl_rf_model.joblib"

os.makedirs("outputs", exist_ok=True)

# Load existing SignVision dataset
df = pd.read_csv(DATA_PATH)

# Original collector's feature format
FEATURE_COLUMNS = [
    f"{axis}_{i}"
    for i in range(21)
    for axis in ("x", "y", "z")
]

required = FEATURE_COLUMNS + ["label"]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

df = df.dropna(subset=required)

X = df[FEATURE_COLUMNS].astype(float)
y = df["label"].astype(str).str.upper().str.strip()

print("Dataset shape:", X.shape)
print("\nClass distribution:")
print(y.value_counts().sort_index())

if y.nunique() < 2:
    raise ValueError("At least two classes are required.")

if y.value_counts().min() < 2:
    raise ValueError("Each class needs at least two samples.")

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=300,
    max_features="sqrt",
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

print("\nTraining model...")

model.fit(X_train, y_train)

# Evaluation
predictions = model.predict(X_test)

print(
    "\nAccuracy:",
    round(accuracy_score(y_test, predictions) * 100, 2),
    "%"
)

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=model.classes_
    )
)

# Save model
joblib.dump(
    {
        "model": model,
        "feature_columns": FEATURE_COLUMNS,
        "classes": list(model.classes_)
    },
    MODEL_PATH
)

print("\nModel saved successfully:", MODEL_PATH)
