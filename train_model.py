
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load dataset
DATASET_PATH = BASE_DIR / "Crop_recommendation.csv"

data = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("\nDataset shape:", data.shape)
print("\nFirst 5 rows:")
print(data.head())

# Features and target
X = data.drop("label", axis=1)
y = data["label"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Train Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Training Completed!")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save trained model
MODEL_PATH = BASE_DIR / "crop_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully as crop_model.pkl")
