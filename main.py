from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import pickle
import json
import os
import subprocess

app = FastAPI(title="Equipment Failure Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "final_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
MEANS_PATH = os.path.join(BASE_DIR, "feature_means.json")

model = None
scaler = None
metrics = None
FEATURE_MEAN = None
FEATURES = None


def load_artifacts():
    global model, scaler, metrics, FEATURE_MEAN, FEATURES

    if not all(os.path.exists(p) for p in [MODEL_PATH, SCALER_PATH, METRICS_PATH, MEANS_PATH]):
        return False

    model = pickle.load(open(MODEL_PATH, "rb"))
    scaler = pickle.load(open(SCALER_PATH, "rb"))

    with open(METRICS_PATH) as f:
        metrics = json.load(f)

    with open(MEANS_PATH) as f:
        FEATURE_MEAN = json.load(f)

    FEATURES = list(FEATURE_MEAN.keys())
    return True


load_artifacts()


@app.post("/predict")
def predict(data: dict):

    if model is None:
        raise HTTPException(status_code=400, detail="Model not trained yet")

    row = {f: float(data.get(f, FEATURE_MEAN[f])) for f in FEATURES}

    X = scaler.transform(pd.DataFrame([row]))

    pred = int(model.predict(X)[0])

    return {"prediction": pred, "status": "Failure" if pred else "No Failure"}


@app.post("/predict_csv")
async def predict_csv(file: UploadFile = File(...)):

    if model is None:
        raise HTTPException(status_code=400, detail="Model not trained yet")

    df = pd.read_csv(file.file)

    for col in FEATURES:
        if col not in df:
            df[col] = FEATURE_MEAN[col]

    X = scaler.transform(df[FEATURES])

    df["Prediction"] = model.predict(X)
    df["Prediction_Label"] = df["Prediction"].map({0: "No Failure", 1: "Failure"})

    return {"rows": len(df), "results": df.to_dict("records")}


@app.get("/metrics.json")
def get_metrics():

    if metrics is None:
        raise HTTPException(status_code=400, detail="Metrics not available. Train model first.")

    return metrics


@app.post("/train")
async def train(file: UploadFile = File(...)):

    csv_path = os.path.join(BASE_DIR, "uploaded_train.csv")

    with open(csv_path, "wb") as f:
        f.write(await file.read())

    subprocess.run(["python", "train_model.py", csv_path], cwd=BASE_DIR)

    if not load_artifacts():
        raise HTTPException(status_code=500, detail="Training failed")

    return {"status": "Model trained successfully"}
