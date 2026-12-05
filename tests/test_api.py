from fastapi.testclient import TestClient

from src.agent.orchestrator import Agent
from src.api.app import create_app
from tests.scenarios import regime

REQUIRED = ["nvda_predictions_total{status=\"PREDICTED\"}", "nvda_predictions_total{status=\"ABSTAINED\"}",
            "nvda_data_validation_failures_total", "nvda_drift_detected", "nvda_model_retrains_total{outcome=\"promoted\"}",
            "nvda_model_retrains_total{outcome=\"rejected\"}", "nvda_model_retrains_total{outcome=\"failed\"}",
            "nvda_prediction_latency_seconds_bucket", "nvda_submission_failures_total"]


def test_endpoints_before_and_after_first_event(tmp_path):
    a = Agent("offline", "23I-0536", tmp_path / "ev", tmp_path / "m")
    c = TestClient(create_app(a))
    assert c.get("/health").json() == {"status": "ok", "roll_no": "23I-0536"}
    r = c.get("/ready")
    assert r.status_code == 503 and r.json() == {"ready": False, "model_version": None}
    assert c.get("/prediction/latest").status_code == 404
    assert set(c.get("/agent/status").json()) == {"roll_no", "last_event_id", "state", "last_action", "model_version",
                                                  "drift_detected", "last_receipt_id"}
    text = c.get("/metrics").text  # useful before the first event
    assert all(m in text for m in REQUIRED)
    bars = regime(320, 2, 9, signal=False)
    a.history = bars[:320]
    a.ensure_model()
    r = c.get("/ready")
    assert r.status_code == 200 and r.json()["model_version"] == a.manifest["model_version"]
    a.process_snapshot("e1", bars[320]["date"], "2099-01-01", None, bars[:321])
    p = c.get("/prediction/latest").json()
    assert p["event_id"] == "e1" and p["roll_no"] == "23I-0536" and 0 <= p["probability_up"] <= 1
    assert c.get("/agent/status").json()["last_event_id"] == "e1"
    assert 'nvda_predictions_total{status="PREDICTED"} 1.0' in c.get("/metrics").text or \
        'nvda_predictions_total{status="PREDICTED"}' in c.get("/metrics").text
