from fastapi import FastAPI, HTTPException
from contextlib import asynccontextmanager
import pandas as pd

from app.schemas import HeartDiseaseInput, PredictionResponse
from app.model_loader import get_model, load_model

FEATURE_LIST = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(
    title="Heart Disease Prediction API",
    description="Predicts the presence of heart disease using a trained ML classifier.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "message": "Service is running"}


@app.get("/info", tags=["System"])
def model_info():
    _, metadata = get_model()
    return {
        "model_type": metadata["model_type"],
        "features": metadata["features"],
        "training_accuracy": metadata["training_accuracy"],
        "description": "Binary classifier: predicts presence (true) or absence (false) of heart disease",
    }


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(data: HeartDiseaseInput):
    model, _ = get_model()

    features = pd.DataFrame([{
        "age": data.age, "sex": data.sex, "cp": data.cp,
        "trestbps": data.trestbps, "chol": data.chol, "fbs": data.fbs,
        "restecg": data.restecg, "thalach": data.thalach, "exang": data.exang,
        "oldpeak": data.oldpeak, "slope": data.slope, "ca": data.ca, "thal": data.thal,
    }])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    heart_disease = bool(prediction == 1)
    message = (
        "Heart disease detected. Please consult a cardiologist."
        if heart_disease
        else "No heart disease detected. Keep up a healthy lifestyle!"
    )

    return PredictionResponse(
        heart_disease=heart_disease,
        probability=round(float(probability), 4),
        message=message,
    )
