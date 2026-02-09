import pickle
import json
import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "dataset", "equipment_failure_dataset.csv")

MODEL_PATH = os.path.join(BASE_DIR, "final_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

df = pd.read_csv(DATA_PATH)

FEATURES = [c for c in df.columns if c != "failure"]

X = df[FEATURES]
y = df["failure"]

model = pickle.load(open(MODEL_PATH, "rb"))
scaler = pickle.load(open(SCALER_PATH, "rb"))

X_scaled = scaler.transform(X)
y_pred = model.predict(X_scaled)

metrics = {
    "accuracy": round(accuracy_score(y, y_pred), 3),
    "precision": round(precision_score(y, y_pred), 3),
    "recall": round(recall_score(y, y_pred), 3),
    "f1_score": round(f1_score(y, y_pred), 3),
    "confusion_matrix": confusion_matrix(y, y_pred).tolist()
}

with open(os.path.join(BASE_DIR, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

feature_means = X.mean().to_dict()

with open(os.path.join(BASE_DIR, "feature_means.json"), "w") as f:
    json.dump(feature_means, f, indent=4)

print("metrics.json + feature_means.json regenerated")
