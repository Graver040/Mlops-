from fastapi.testclient import TestClient
import numpy as np

from mp265.api.main import app


class _DummyModel:
    def predict(self, df):
        return np.array([18500.0] * len(df))


def test_health_endpoint():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json() == {"status": "ok"}


def test_predict_valid_payload():
    with TestClient(app) as client:
        if getattr(app.state, "model", None) is None:
            app.state.model = _DummyModel()

        payload = {
            "date": "2026-09-15",
            "distance_to_campus_km": 2.5,
            "room_area_sqft": 200,
            "sharing": 2,
            "meals_per_day": 2,
            "building_age_yr": 10,
            "wifi_mbps": 150,
            "furnishing": "full",
            "locality": "Market Side",
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert "predicted_rent_rs" in body
        assert isinstance(body["predicted_rent_rs"], float)


def test_predict_invalid_payload():
    with TestClient(app) as client:
        payload = {
            "date": "2026-09-15",
            "distance_to_campus_km": -5.0,
            "room_area_sqft": 200,
            "sharing": 2,
            "meals_per_day": 2,
            "building_age_yr": 10,
            "wifi_mbps": 150,
            "furnishing": "full",
            "locality": "Invalid Locality",
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422