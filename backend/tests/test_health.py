"""Smoke tests for the FastAPI health-check endpoint."""

from fastapi.testclient import TestClient

from app.main import app


def test_health_endpoint_returns_expected_shape():
    client = TestClient(app)
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["app_name"] == "ExcelRAG"
    assert payload["expected_year"] == 2026
    assert payload["status"] in {"ok", "degraded"}
    assert "connected" in payload["database"]
    assert "detail" in payload["database"]
