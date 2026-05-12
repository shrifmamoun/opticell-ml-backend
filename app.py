import pickle
import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any

from preprocessing import preprocess_sensor_history

app = FastAPI(title="OptiCell ML Backend", version="1.0.0")

# Allow Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "*"], # * added for easy deployment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models
models = {}

# Paths
BASE_DIR = os.path.dirname(__file__)
DEPLOYMENT_DIR = os.path.join(BASE_DIR, "../deployment")

@app.on_event("startup")
async def load_models():
    """Load all ML models into memory once on startup."""
    try:
        # Load Classifier
        clf_path = os.path.join(DEPLOYMENT_DIR, "opticell_clf_model.pkl")
        with open(clf_path, "rb") as f:
            models["classifier"] = pickle.load(f)
            
        # Load Regressor
        reg_path = os.path.join(DEPLOYMENT_DIR, "opticell_reg_model.pkl")
        with open(reg_path, "rb") as f:
            models["regressor"] = pickle.load(f)
            
        # Load Scaler
        scaler_path = os.path.join(DEPLOYMENT_DIR, "opticell_scaler.pkl")
        with open(scaler_path, "rb") as f:
            models["scaler"] = pickle.load(f)
            
        # Load Label Encoder
        encoder_path = os.path.join(DEPLOYMENT_DIR, "opticell_label_encoder.pkl")
        with open(encoder_path, "rb") as f:
            models["encoder"] = pickle.load(f)
            
        print("✅ All ML models loaded successfully.")
    except Exception as e:
        print(f"❌ Failed to load models: {e}")
        # In production, you might want to raise an exception to stop startup
        
class PredictionRequest(BaseModel):
    history: List[Dict[str, Any]]

@app.post("/predict")
async def predict_status(request: PredictionRequest):
    history = request.history
    
    # We need at least 6 records for rolling window 5 + diff1 to avoid NaN
    if len(history) < 6:
        raise HTTPException(status_code=400, detail="Insufficient history. Need at least 6 records.")
        
    try:
        # 1. Feature Engineering
        latest_features_scaled = preprocess_sensor_history(history, models["scaler"])
        
        # 2. Run Classification
        clf_pred = models["classifier"].predict(latest_features_scaled)
        predicted_label = models["encoder"].inverse_transform(clf_pred)[0]
        
        # 3. Run Regression
        reg_pred = models["regressor"].predict(latest_features_scaled)
        predicted_rul = float(reg_pred[0])
        
        # 4. Enforce label consistency with RUL rules (optional safeguard)
        # e.g., if predicted_rul < 5, force label to critical, etc.
        # Here we trust the classifier directly.
        
        return {
            "predicted_label": predicted_label, # 'normal', 'warning', or 'critical'
            "predicted_rul": round(predicted_rul, 2)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

class SequenceRequest(BaseModel):
    history: List[Dict[str, Any]]
    num_predictions: int = 20

@app.post("/predict-sequence")
async def predict_sequence(request: SequenceRequest):
    """
    Sliding-window batch prediction.
    Takes a full sensor history and returns the last N predictions
    using a sliding window of 15 readings.
    
    This powers the AI chat — the AI sees a timeline like:
      [normal, normal, normal, warning, warning, critical, critical]
    so it can detect TRENDS and tell the user what's really happening.
    """
    history = request.history
    window_size = 15
    num_preds = request.num_predictions
    
    if len(history) < window_size:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {window_size} readings. Got {len(history)}."
        )
    
    try:
        results = []
        # Calculate how many windows we can produce
        max_windows = len(history) - window_size + 1
        # Take only the last num_preds windows
        start_idx = max(0, max_windows - num_preds)
        
        for i in range(start_idx, max_windows):
            window = history[i : i + window_size]
            features = preprocess_sensor_history(window, models["scaler"])
            
            clf_pred = models["classifier"].predict(features)
            label = models["encoder"].inverse_transform(clf_pred)[0]
            
            reg_pred = models["regressor"].predict(features)
            rul = float(reg_pred[0])
            
            results.append({
                "index": i + window_size - 1,  # index of the predicted reading
                "predicted_label": label,
                "predicted_rul": round(rul, 2),
            })
        
        # Summary statistics
        labels = [r["predicted_label"] for r in results]
        summary = {
            "total_predictions": len(results),
            "normal_count": labels.count("normal"),
            "warning_count": labels.count("warning"),
            "critical_count": labels.count("critical"),
            "latest_label": labels[-1] if labels else "unknown",
            "latest_rul": results[-1]["predicted_rul"] if results else None,
            "trend": _detect_trend(labels),
        }
        
        return {
            "predictions": results,
            "summary": summary,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Sequence prediction error: {str(e)}")


def _detect_trend(labels: list) -> str:
    """Detect whether the system is improving, degrading, or stable."""
    if len(labels) < 3:
        return "insufficient_data"
    
    severity = {"normal": 0, "warning": 1, "critical": 2}
    scores = [severity.get(l, 0) for l in labels]
    
    # Compare first half vs second half
    mid = len(scores) // 2
    first_avg = sum(scores[:mid]) / max(mid, 1)
    second_avg = sum(scores[mid:]) / max(len(scores) - mid, 1)
    
    diff = second_avg - first_avg
    if diff > 0.3:
        return "degrading"
    elif diff < -0.3:
        return "improving"
    return "stable"


@app.get("/health")
async def health_check():
    return {"status": "ok", "models_loaded": "classifier" in models}
