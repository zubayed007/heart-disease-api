import joblib
import os
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "model" / "heart_model.joblib"

_model = None
_model_metadata = None


def load_model():
    global _model, _model_metadata
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found at {MODEL_PATH}. "
            "Run train.py first to train and save the model."
        )
    data = joblib.load(MODEL_PATH)
    _model = data["model"]
    _model_metadata = data["metadata"]
    return _model, _model_metadata


def get_model():
    global _model, _model_metadata
    if _model is None:
        load_model()
    return _model, _model_metadata
