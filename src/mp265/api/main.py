from datetime import date, datetime, timezone
import json
import logging
from pathlib import Path
import time
from typing import Literal

import joblib
import mlflow
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        log_record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if hasattr(record, "extra_fields"):
            log_record.update(record.extra_fields)
        return json.dumps(log_record)


logger = logging.getLogger("mp265.api")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
logger.propagate = False


ROOT = Path(__file__).resolve().parents[3]
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"
MODEL_URI = "models:/MP265_PG_Rent_Model@champion"
FALLBACK_MODEL_PATH = ROOT / "models" / "model.joblib"


app = FastAPI(
    title="MP265 PG Room Rent Prediction API",
    description="API for PG room rent prediction in Surat",
    version="1.0.0",
)


class PredictionInput(BaseModel):
    date: date
    distance_to_campus_km: float = Field(gt=0, description="Distance from campus in kilometres")
    room_area_sqft: float = Field(gt=0)
    sharing: int = Field(ge=1, le=4)
    meals_per_day: int = Field(ge=0)
    building_age_yr: float = Field(ge=0)
    wifi_mbps: int = Field(ge=0, le=550)
    furnishing: Literal["full", "semi", "unfurnished"]
    locality: Literal["Market Side", "Sector East", "Sector West"]


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)
    logger.info(
        "http_request",
        extra={
            "extra_fields": {
                "event": "http_request",
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            }
        },
    )
    return response


@app.on_event("startup")
def load_model():
    """Load the current MLflow champion model (with local joblib fallback)."""
    try:
        mlflow.set_tracking_uri(TRACKING_URI)
        app.state.model = mlflow.pyfunc.load_model(MODEL_URI)
        logger.info("model_loaded", extra={"extra_fields": {"source": MODEL_URI}})
    except Exception as exc:
        if FALLBACK_MODEL_PATH.exists():
            app.state.model = joblib.load(FALLBACK_MODEL_PATH)
            logger.info("model_loaded", extra={"extra_fields": {"source": str(FALLBACK_MODEL_PATH)}})
        else:
            logger.error("model_load_failed", extra={"extra_fields": {"error": str(exc)}})


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict_rent(data: PredictionInput):
    try:
        model = getattr(app.state, "model", None)
        if model is None:
            raise HTTPException(status_code=503, detail="Model is not loaded")

        input_data = pd.DataFrame([data.model_dump()])
        input_data["date"] = pd.to_datetime(input_data["date"])
        input_data["month"] = input_data["date"].dt.month
        input_data["day_of_week"] = input_data["date"].dt.dayofweek
        input_data = input_data.drop(columns=["date"])

        prediction = round(float(model.predict(input_data)[0]), 2)

        logger.info(
            "prediction_served",
            extra={
                "extra_fields": {
                    "event": "prediction_served",
                    "locality": data.locality,
                    "furnishing": data.furnishing,
                    "predicted_rent_rs": prediction,
                }
            },
        )
        return {"predicted_rent_rs": prediction}

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("prediction_failed", extra={"extra_fields": {"error": str(exc)}})
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}") from exc