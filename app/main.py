# app/main.py

import os
import json
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.schemas import DiabetesInput, PredictionOutput

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "diabetes_model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

app = FastAPI(
    title="Diabetes Prediction API",
    description="Predict diabetes using a trained machine learning model",
    version="1.0",
)

# CORS setup for frontend usage
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None
metrics_cache = None

@app.on_event("startup")
async def load_model():
    global model, metrics_cache
    try:
        model = joblib.load(MODEL_PATH)
    except Exception as e:
        print(f"Could not load model: {e}")

    try:
        if os.path.exists(METRICS_PATH):
            with open(METRICS_PATH, "r") as f:
                metrics_cache = json.load(f)
    except:
        metrics_cache = None


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/metrics")
async def get_metrics():
    if metrics_cache is None:
        raise HTTPException(status_code=404, detail="Metrics not available. Train the model.")
    return metrics_cache


@app.post("/predict", response_model=PredictionOutput)
async def predict(data: DiabetesInput):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded.")

    features = np.array([[
        data.Pregnancies, data.Glucose, data.BloodPressure,
        data.SkinThickness, data.Insulin, data.BMI,
        data.DiabetesPedigreeFunction, data.Age
    ]])

    try:
        pred = model.predict(features)[0]

        try:
            confidence = float(model.predict_proba(features)[0][1])
        except:
            confidence = 1.0

        result_text = "Diabetic" if pred == 1 else "Not Diabetic"

        return {
            "prediction": int(pred),
            "result": result_text,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
