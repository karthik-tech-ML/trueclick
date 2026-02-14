"""
FastAPI serving endpoint for TrueClick invalid click detection.

Loads the trained XGBoost model + feature engine at startup.
Accepts raw engagement events, runs the full feature pipeline,
returns P(valid) for each event.

    uvicorn src.api:app --port 8000
"""
import hashlib
from contextlib import asynccontextmanager
from datetime import datetime

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.config import DATA_DIR, PROJECT_ROOT, VELOCITY_THRESHOLDS
from src.features.feature_pipeline import TrueClickFeatureEngine
from src.models.fraud_classifier import TrueClickClassifier

# --- Constants ---

MODEL_VERSION = "trueclick_xgboost_v1"
MODEL_PATH = PROJECT_ROOT / "models" / "artifacts" / MODEL_VERSION
TRAINING_DATA = DATA_DIR / "email_engagement_events.parquet"

# From notebook 05 evaluation; callers can override per-request
OPTIMAL_THRESHOLD = 0.60

MAX_BATCH = 10_000

# --- Module state (populated by lifespan) ---

_model: TrueClickClassifier | None = None
_engine: TrueClickFeatureEngine | None = None


# --- Pydantic schemas ---


class EngagementEvent(BaseModel):
    """Single email engagement event for scoring."""

    event_id: str
    email_address: str
    campaign_id: str
    send_timestamp: datetime
    event_timestamp: datetime
    time_to_event_ms: int
    user_agent: str
    device_type: str
    email_client: str
    ip_address: str | None = None
    # Auto-derived if omitted
    click_velocity_category: str | None = None
    hour_of_day: int | None = None
    day_of_week: int | None = None


class PredictRequest(BaseModel):
    events: list[EngagementEvent]
    threshold: float | None = None


class EventPrediction(BaseModel):
    event_id: str
    probability: float
    is_valid: bool
    threshold_used: float


class PredictResponse(BaseModel):
    predictions: list[EventPrediction]
    model_version: str
    n_events: int
    threshold_used: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    engine_fitted: bool
    model_version: str
    optimal_threshold: float
    n_features: int


# --- Helpers ---


def _velocity_cat(ms: int) -> str:
    """Derive click velocity bucket from raw milliseconds."""
    if ms < VELOCITY_THRESHOLDS["instant"]:
        return "instant"
    if ms < VELOCITY_THRESHOLDS["fast"]:
        return "fast"
    if ms < VELOCITY_THRESHOLDS["normal"]:
        return "normal"
    return "slow"


def _events_to_dataframe(events: list[EngagementEvent]) -> pd.DataFrame:
    """
    Convert API events to the DataFrame the feature pipeline expects.
    Derives columns the caller shouldn't need to compute (domain,
    is_weekend, email_hash, etc.).
    """
    rows = []
    for e in events:
        hour = e.hour_of_day if e.hour_of_day is not None else e.event_timestamp.hour
        dow = e.day_of_week if e.day_of_week is not None else e.event_timestamp.weekday()
        vel = e.click_velocity_category or _velocity_cat(e.time_to_event_ms)

        rows.append(
            {
                "event_id": e.event_id,
                "email_address": e.email_address,
                "email_hash": hashlib.sha256(e.email_address.encode()).hexdigest(),
                "campaign_id": e.campaign_id,
                "send_timestamp": pd.Timestamp(e.send_timestamp),
                "event_timestamp": pd.Timestamp(e.event_timestamp),
                "time_to_event_ms": e.time_to_event_ms,
                "user_agent": e.user_agent,
                "ip_address": e.ip_address or "",
                "device_type": e.device_type,
                "email_client": e.email_client,
                "hour_of_day": hour,
                "day_of_week": dow,
                "is_weekend": dow >= 5,
                "is_business_hours": (9 <= hour < 17) and (dow < 5),
                "domain": e.email_address.split("@")[1] if "@" in e.email_address else "",
                "disposable_domain": False,
                "click_velocity_category": vel,
                "time_since_send_hours": e.time_to_event_ms / 3_600_000,
                # Dummy labels — pipeline expects these columns but
                # transform() doesn't read them
                "is_valid": 0,
                "traffic_type": "",
            }
        )

    return pd.DataFrame(rows)


# --- App lifecycle ---


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model + fit feature engine once at startup."""
    global _model, _engine

    # Load trained XGBoost from disk
    _model = TrueClickClassifier.load(MODEL_PATH)

    # Fit feature engine to learn label encoders.
    # Encoders aren't serialized (yet), so we refit from the same
    # training data. ~2s for 50K rows, runs once at startup.
    train_df = pd.read_parquet(TRAINING_DATA)
    _engine = TrueClickFeatureEngine()
    _engine.fit_transform(train_df)

    yield


app = FastAPI(
    title="TrueClick API",
    description="Invalid email click detection — scores engagement events as valid or invalid.",
    version="0.1.0",
    lifespan=lifespan,
)


# --- Endpoints ---


@app.get("/health", response_model=HealthResponse)
async def health():
    """Liveness check + model metadata."""
    return HealthResponse(
        status="healthy" if _model and _engine else "degraded",
        model_loaded=_model is not None,
        engine_fitted=_engine is not None and _engine._fitted,
        model_version=MODEL_VERSION,
        optimal_threshold=OPTIMAL_THRESHOLD,
        n_features=len(_engine.get_feature_names()) if _engine else 0,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(req: PredictRequest):
    """
    Score a batch of engagement events.

    Send multiple events per user for accurate behavioral features.
    Single-event requests work but behavioral aggregates degrade
    (user_std=0, user_total_events=1). Use /predict/single for
    convenience but understand the tradeoff.
    """
    if _model is None or _engine is None:
        raise HTTPException(503, "Model not loaded. Check startup logs.")

    if not req.events:
        raise HTTPException(422, "Empty event list.")

    if len(req.events) > MAX_BATCH:
        raise HTTPException(422, f"Batch too large. Max {MAX_BATCH:,} events.")

    threshold = req.threshold if req.threshold is not None else OPTIMAL_THRESHOLD

    try:
        df = _events_to_dataframe(req.events)
        X, _ = _engine.transform(df)
        probas = _model.predict_proba(X)
    except Exception as exc:
        raise HTTPException(500, f"Prediction failed: {exc}")

    preds = (probas >= threshold).astype(int)

    predictions = [
        EventPrediction(
            event_id=e.event_id,
            probability=round(float(p), 6),
            is_valid=bool(pred),
            threshold_used=threshold,
        )
        for e, p, pred in zip(req.events, probas, preds)
    ]

    return PredictResponse(
        predictions=predictions,
        model_version=MODEL_VERSION,
        n_events=len(predictions),
        threshold_used=threshold,
    )


@app.post("/predict/single", response_model=EventPrediction)
async def predict_single(event: EngagementEvent, threshold: float | None = None):
    """
    Score a single engagement event. Convenience wrapper around /predict.

    WARNING: behavioral features degrade for single events (user_std=0,
    user_total_events=1). For production accuracy, batch events by user.
    """
    req = PredictRequest(events=[event], threshold=threshold)
    resp = await predict(req)
    return resp.predictions[0]
