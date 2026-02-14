"""
Tests for the FastAPI serving endpoint.

Module-scoped client triggers model load + engine fit once.
"""
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    """TestClient triggers lifespan (model load, engine fit). ~3s."""
    from src.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture
def human_event() -> dict:
    """Realistic human click — 4 hours after send, desktop Chrome."""
    return {
        "event_id": "test_human_001",
        "email_address": "john.smith1234@gmail.invalid",
        "campaign_id": "CAMP_0001",
        "send_timestamp": "2024-01-15T10:30:00",
        "event_timestamp": "2024-01-15T14:22:00",
        "time_to_event_ms": 13920000,
        "user_agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0.0.0",
        "device_type": "desktop",
        "email_client": "Gmail",
    }


@pytest.fixture
def bot_event() -> dict:
    """Bot-like click — 200ms after send, bot UA, unknown device."""
    return {
        "event_id": "test_bot_001",
        "email_address": "scan_target42@yahoo.invalid",
        "campaign_id": "CAMP_0001",
        "send_timestamp": "2024-01-15T10:30:00",
        "event_timestamp": "2024-01-15T10:30:00",
        "time_to_event_ms": 200,
        "user_agent": "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
        "device_type": "unknown",
        "email_client": "Unknown",
    }


# --- Health ---


class TestHealth:
    def test_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_model_loaded(self, client):
        data = client.get("/health").json()
        assert data["model_loaded"] is True

    def test_engine_fitted(self, client):
        data = client.get("/health").json()
        assert data["engine_fitted"] is True

    def test_feature_count(self, client):
        data = client.get("/health").json()
        assert data["n_features"] == 60

    def test_status_healthy(self, client):
        data = client.get("/health").json()
        assert data["status"] == "healthy"


# --- Predict (batch) ---


class TestPredict:
    def test_single_event_returns_prediction(self, client, human_event):
        r = client.post("/predict", json={"events": [human_event]})
        assert r.status_code == 200
        data = r.json()
        assert data["n_events"] == 1
        assert len(data["predictions"]) == 1

    def test_batch_returns_correct_count(self, client, human_event, bot_event):
        r = client.post("/predict", json={"events": [human_event, bot_event]})
        assert r.status_code == 200
        assert r.json()["n_events"] == 2

    def test_probability_range(self, client, human_event):
        r = client.post("/predict", json={"events": [human_event]})
        prob = r.json()["predictions"][0]["probability"]
        assert 0.0 <= prob <= 1.0

    def test_event_ids_match_input(self, client, human_event, bot_event):
        r = client.post("/predict", json={"events": [human_event, bot_event]})
        ids = [p["event_id"] for p in r.json()["predictions"]]
        assert ids == ["test_human_001", "test_bot_001"]

    def test_custom_threshold(self, client, human_event):
        # Very high threshold — likely marks as invalid
        r = client.post(
            "/predict",
            json={"events": [human_event], "threshold": 0.999},
        )
        assert r.json()["threshold_used"] == 0.999

    def test_model_version_in_response(self, client, human_event):
        r = client.post("/predict", json={"events": [human_event]})
        assert r.json()["model_version"] == "trueclick_xgboost_v1"

    def test_empty_events_returns_422(self, client):
        r = client.post("/predict", json={"events": []})
        assert r.status_code == 422

    def test_missing_required_field_returns_422(self, client):
        r = client.post("/predict", json={"events": [{"event_id": "incomplete"}]})
        assert r.status_code == 422


# --- Predict single ---


class TestPredictSingle:
    def test_returns_prediction(self, client, human_event):
        r = client.post("/predict/single", json=human_event)
        assert r.status_code == 200
        data = r.json()
        assert "probability" in data
        assert "is_valid" in data
        assert data["event_id"] == "test_human_001"

    def test_matches_batch(self, client, human_event):
        """Single endpoint should return same probability as batch."""
        r_single = client.post("/predict/single", json=human_event)
        r_batch = client.post("/predict", json={"events": [human_event]})
        p_single = r_single.json()["probability"]
        p_batch = r_batch.json()["predictions"][0]["probability"]
        assert abs(p_single - p_batch) < 1e-6


# --- Behavioral signal checks ---


class TestBehavioralSignals:
    def test_human_scores_higher_than_bot(self, client, human_event, bot_event):
        """Human-like event should have higher P(valid) than bot-like."""
        r = client.post("/predict", json={"events": [human_event, bot_event]})
        preds = r.json()["predictions"]
        human_prob = preds[0]["probability"]
        bot_prob = preds[1]["probability"]
        assert human_prob > bot_prob
