"""
api.py
======
PART 2: API DEPLOYMENT

A FastAPI app that loads model.pkl + preprocessor.pkl (created by
train_model.py) and serves price predictions.

RUN:
    uvicorn api:app --reload --port 8000

Then visit:
    http://localhost:8000          -> usage info
    http://localhost:8000/docs     -> interactive Swagger docs
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

# ----------------------------------------------------------------------
# Load model + preprocessor at startup
# ----------------------------------------------------------------------
MODEL_PATH = BASE_DIR / "model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"
LOCATIONS_PATH = BASE_DIR / "locations.json"

if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
    raise FileNotFoundError(
        "model.pkl / preprocessor.pkl not found. "
        "Run 'python train_model.py' first to train and save the model."
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

with open(PREPROCESSOR_PATH, "rb") as f:
    preprocessor = pickle.load(f)

encoder = preprocessor["encoder"]
feature_columns = preprocessor["feature_columns"]
numeric_columns = preprocessor["numeric_columns"]
best_model_name = preprocessor.get("best_model_name", "unknown")

# Valid locations (used for input validation)
if LOCATIONS_PATH.exists():
    with open(LOCATIONS_PATH) as f:
        VALID_LOCATIONS = json.load(f)
else:
    # Fall back to whatever the encoder learned
    VALID_LOCATIONS = encoder.categories_[0].tolist()


# ----------------------------------------------------------------------
# FastAPI app + request/response models
# ----------------------------------------------------------------------
app = FastAPI(
    title="Real Estate Price Prediction API",
    description="Predicts apartment prices based on view, size, and location.",
    version="1.0.0",
)


class PredictionRequest(BaseModel):
    view: int = Field(..., ge=0, le=1, description="1 if the apartment has a view, 0 otherwise")
    size: float = Field(..., gt=0, description="Apartment size (sq ft / sq m)")
    location: str = Field(..., description="Location category, e.g. 'Downtown'")

    class Config:
        json_schema_extra = {
            "example": {"view": 1, "size": 850, "location": "Downtown"}
        }


class PredictionResponse(BaseModel):
    predicted_price: float
    predicted_price_formatted: str
    model_used: str
    input_received: PredictionRequest


# ----------------------------------------------------------------------
# Routes
# ----------------------------------------------------------------------
@app.get("/")
def read_root():
    """Basic usage info."""
    return {
        "message": "Real Estate Price Prediction API",
        "model_in_use": best_model_name,
        "how_to_use": {
            "endpoint": "/predict",
            "method": "POST",
            "body_example": {"view": 1, "size": 850, "location": "Downtown"},
        },
        "valid_locations": VALID_LOCATIONS,
        "docs": "/docs",
    }


@app.get("/locations")
def get_locations():
    """Return the list of valid location values."""
    return {"locations": VALID_LOCATIONS}


@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):
    """
    Predict apartment price from view, size, and location.

    Example request body:
        {"view": 1, "size": 850, "location": "Downtown"}
    """
    # --- Validate location ---
    if request.location not in VALID_LOCATIONS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Invalid location '{request.location}'. "
                f"Valid options are: {VALID_LOCATIONS}"
            ),
        )

    # --- Validate size (basic sanity check) ---
    if request.size <= 0 or request.size > 100000:
        raise HTTPException(
            status_code=422,
            detail="Field 'size' must be a positive number (and realistic, <= 100000).",
        )

    try:
        # Build a single-row DataFrame matching training-time format
        input_df = pd.DataFrame(
            [{"view": request.view, "size": request.size, "location": request.location}]
        )

        # One-hot encode location using the SAME encoder fit during training
        location_encoded = encoder.transform(input_df[["location"]])
        location_feature_names = encoder.get_feature_names_out(["location"])
        location_df = pd.DataFrame(location_encoded, columns=location_feature_names)

        # Combine numeric + encoded categorical features, in the exact
        # column order the model was trained on
        X = pd.concat([input_df[numeric_columns], location_df], axis=1)
        X = X.reindex(columns=feature_columns, fill_value=0)

        prediction = model.predict(X)[0]
        prediction = float(max(0, prediction))  # prices can't be negative

        return PredictionResponse(
            predicted_price=round(prediction, 2),
            predicted_price_formatted=f"${prediction:,.2f}",
            model_used=best_model_name,
            input_received=request,
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")


# ----------------------------------------------------------------------
# Run directly with: python api.py  (alternative to uvicorn command)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
