"""
Train a heart disease classifier and save to model/heart_model.joblib.

Usage:
    python train.py                     # uses data/heart.csv (download from Kaggle)
    python train.py --use-sample        # uses built-in sample data for testing
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "heart_model.joblib"
DATA_PATH = Path("data") / "heart.csv"

FEATURES = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]
TARGET = "target"


def load_kaggle_data():
    if not DATA_PATH.exists():
        print(f"ERROR: {DATA_PATH} not found.")
        print("Download 'heart.csv' from https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset")
        print("and place it in the data/ folder, or run with --use-sample flag.")
        sys.exit(1)
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def make_sample_data(n=500, seed=42):
    """Generate synthetic data resembling the UCI Heart Disease dataset."""
    rng = np.random.default_rng(seed)
    data = {
        "age":      rng.integers(29, 78, n),
        "sex":      rng.integers(0, 2, n),
        "cp":       rng.integers(0, 4, n),
        "trestbps": rng.integers(94, 200, n),
        "chol":     rng.integers(126, 565, n),
        "fbs":      rng.integers(0, 2, n),
        "restecg":  rng.integers(0, 3, n),
        "thalach":  rng.integers(71, 202, n),
        "exang":    rng.integers(0, 2, n),
        "oldpeak":  rng.uniform(0, 6.2, n).round(1),
        "slope":    rng.integers(0, 3, n),
        "ca":       rng.integers(0, 5, n),
        "thal":     rng.integers(0, 4, n),
    }
    df = pd.DataFrame(data)
    # Simple synthetic target (not medically meaningful)
    score = (
        (df["age"] > 55).astype(int) +
        (df["cp"] > 1).astype(int) +
        (df["thalach"] < 140).astype(int) +
        (df["exang"] == 1).astype(int) +
        (df["oldpeak"] > 2).astype(int)
    )
    df["target"] = (score >= 3).astype(int)
    print(f"Generated synthetic dataset: {n} samples")
    return df


def train(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])

    pipeline.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, pipeline.predict(X_train))
    test_acc = accuracy_score(y_test, pipeline.predict(X_test))

    print(f"\nTraining accuracy : {train_acc:.4f}")
    print(f"Test accuracy     : {test_acc:.4f}")
    print("\nClassification Report (test set):")
    print(classification_report(y_test, pipeline.predict(X_test),
                                 target_names=["No Disease", "Disease"]))

    return pipeline, train_acc, test_acc


def save_model(pipeline, train_acc):
    MODEL_DIR.mkdir(exist_ok=True)
    payload = {
        "model": pipeline,
        "metadata": {
            "model_type": "RandomForestClassifier (scikit-learn Pipeline with StandardScaler)",
            "features": FEATURES,
            "training_accuracy": round(train_acc, 4),
        },
    }
    joblib.dump(payload, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--use-sample", action="store_true",
                        help="Use synthetic sample data instead of Kaggle CSV")
    args = parser.parse_args()

    df = make_sample_data() if args.use_sample else load_kaggle_data()
    pipeline, train_acc, _ = train(df)
    save_model(pipeline, train_acc)


if __name__ == "__main__":
    main()
