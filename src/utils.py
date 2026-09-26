"""
utils.py
Shared helper functions: model/scaler persistence and output directory setup.
"""

import os
import joblib

MODELS_DIR = "models"
VIS_DIR = "visualizations"


def ensure_output_dirs():
    """Ensure models/ and visualizations/ directories exist."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(VIS_DIR, exist_ok=True)


def save_model(model, filename: str = "fraud_stacked_model.pkl"):
    ensure_output_dirs()
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(model, path)
    print(f"Model saved to {path}")
    return path


def save_scaler(scaler, filename: str = "fraud_scaler.pkl"):
    ensure_output_dirs()
    path = os.path.join(MODELS_DIR, filename)
    joblib.dump(scaler, path)
    print(f"Scaler saved to {path}")
    return path


def load_model(filename: str = "fraud_stacked_model.pkl"):
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)


def load_scaler(filename: str = "fraud_scaler.pkl"):
    path = os.path.join(MODELS_DIR, filename)
    return joblib.load(path)