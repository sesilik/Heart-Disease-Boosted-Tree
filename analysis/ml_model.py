import pandas as pd
import sqlite3
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import joblib

# Paths
db_path = os.path.join("..", "data", "processed", "heart.db")
model_path = os.path.join("..", "models", "xgb_heart_model.pkl")

# Connect to database and load cleaned table
conn = sqlite3.connect(db_path)
df = pd.read_sql("SELECT * FROM heart_clean", conn)
conn.close()

print("Dataset loaded. Shape:", df.shape)

# Define features and target
X = df.drop("condition", axis=1)
y = df["condition"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# XGBoost Model
model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.9,
    colsample_bytree=0.9,
    eval_metric="logloss"
)

print("Training model...")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Metrics
print("\n=== MODEL PERFORMANCE ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
os.makedirs(os.path.join("..", "models"), exist_ok=True)
joblib.dump(model, model_path)

print("\n✔ Model saved at:", model_path)

