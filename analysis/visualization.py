import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.metrics import roc_curve, auc, confusion_matrix

# Paths
db_path = os.path.join("..", "data", "processed", "heart.db")
model_path = os.path.join("..", "models", "xgb_heart_model.pkl")
output_dir = "../outputs"
os.makedirs(output_dir, exist_ok=True)

# Load data
conn = sqlite3.connect(db_path)
df = pd.read_sql("SELECT * FROM heart_clean", conn)
conn.close()

X = df.drop("condition", axis=1)
y = df["condition"]

# Load model
model = joblib.load(model_path)

# Predict probabilities
y_prob = model.predict_proba(X)[:, 1]

# ROC Curve
fpr, tpr, _ = roc_curve(y, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1], [0,1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "roc_curve.png"))
plt.close()

# Confusion Matrix Heatmap
y_pred = model.predict(X)
cm = confusion_matrix(y, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()

print("✔ All visualizations saved to outputs/")

