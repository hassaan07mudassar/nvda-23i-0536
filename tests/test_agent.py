import json
import socket

import pytest

from src import policy as P
from src.agent.orchestrator import Agent
from src.client.market_api import ConfigError, MarketClient, iso, validate_prediction
from src.data.validation import canonical_sha256
from src.ml import drift
from tests.mock_server import MockMarket, corrupt, make_bars
from tests.scenarios import regime, stream


def events(d, action=None):
    out = [json.loads(x) for x in (d / "agent_events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [e for e in out if action is None or e["action"] == action]


def offline_agent(tmp, bars_old):
    a = Agent("offline", "23I-0536", tmp / "ev", tmp / "models")
    a.history = list(bars_old)
    a.ensure_model()
    assert a.model is not None
    return a


# ---------- mode safety -------------------------------------------------------------------------------
def test_offline_never_touches_network_and_replay_fails_fast(tmp_path, monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("network touched in offline mode")

    monkeypatch.setattr(requests, "request", boom)
    monkeypatch.setattr(socket.socket, "connect", boom)
    bars = regime(320, 20, 3, signal=False)
    a = Agent.from_env({"DATA_MODE": "offline", "ROLL_NO": "23I-0536", "EVIDENCE_PATH": str(tmp_path / "ev"),
                        "MODELS_PATH": str(tmp_path / "m")})
    assert a.client is None and a.mode == "offline"
    a.history = bars[:320]
    a.ensure_model()
    for k in range(321, 341):
        p = a.process_snapshot(f"e{k}", bars[k - 1]["date"], "2099-01-01", None, bars[:k])
    assert p["status"] == "PREDICTED" and any(e["outcome"] == "SKIPPED_OFFLINE" for e in events(tmp_path / "ev", "SUBMIT"))
    base = {"DATA_MODE": "replay", "ROLL_NO": "23I-0536", "MARKET_API_URL": "http://x", "MARKET_API_TOKEN": "t",
            "SESSION_ID": "s", "EVIDENCE_PATH": str(tmp_path / "ev2")}
    for missing in ("MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID", "ROLL_NO"):
        with pytest.raises(ConfigError, match=missing):
            Agent.from_env({k: v for k, v in base.items() if k != missing})
    assert not (tmp_path / "ev2").exists()  # failed before touching disk
    with pytest.raises(ConfigError):
        Agent("offline", "1", tmp_path / "e", tmp_path / "m", client=object())
    with pytest.raises(ConfigError):
        Agent("replay", "1", tmp_path / "e", tmp_path / "m")


# ---------- drift ---------------------------------------------------------------------------------------
def test_drift_detects_shift_and_ignores_noise():
    b = regime(500, 40, 4, signal=False)
    ref = drift.drift_frame(b[:400])
    assert not drift.data_drift(ref, drift.drift_frame(b[:480]))["detected"]
    d = drift.data_drift(ref, drift.drift_frame(b))
    assert d["detected"] and d["statistic"] > P.PSI_THRESHOLD and d["threshold"] == P.PSI_THRESHOLD
    assert drift.data_drift(ref, drift.drift_frame(b[:420]))["status"] in ("OK", "INSUFFICIENT")
    assert drift.perf_drift([0.5] * 10)["status"] == "INSUFFICIENT"
    assert drift.perf_drift([0.5] * 25)["detected"] and not drift.perf_drift([0.2] * 25)["detected"]


def test_malformed_data_is_not_drift(tmp_path):
    bars = regime(320, 5, 5, signal=False)
    a = offline_agent(tmp_path, bars[:320])
    a.process_snapshot("e1", bars[320]["date"], "2099-01-01", None, bars[:321])
    before = list(a.history)
    bad = corrupt(bars[:322], "null_close")
    p = a.process_snapshot("e2", bad[-1]["date"], "2099-01-01", None, bad)
    assert (p["status"], p["reason_code"]) == ("ABSTAINED", "INVALID_DATA") and p["data_sha256"] == canonical_sha256(bad)
    validate_prediction(p)
    assert a.history == before and a.counters["validation_failures"] == 1
    dc = events(tmp_path / "ev", "DRIFT_CHECK")[-1]
    assert dc["outcome"] == "SKIPPED_INVALID_DATA" and dc["event_id"] == "e2"
    assert not a.state["drift_detected"] and a.thread is None  # no retrain from bad data


def test_abstentions_insufficient_and_model_unavailable(tmp_path):
    bars = regime(320, 3, 6, signal=False)
    a = Agent("offline", "23I-0536", tmp_path / "ev", tmp_path / "m")
    p = a.process_snapshot("e1", bars[9]["date"], "2099-01-01", None, bars[:10])
    assert p["reason_code"] == "MODEL_UNAVAILABLE" and p["status"] == "ABSTAINED"
    a = offline_agent(tmp_path / "x", bars[:320])
    a.history = bars[:5]
    p = a.process_snapshot("e2", bars[9]["date"], "2099-01-01", None, bars[:10])
    assert p["reason_code"] == "INSUFFICIENT_DATA"


# ---------- quality gate (deterministic unit tests) ---------------------------------------------------
class Fake:
    def __init__(self, p):
        self.p = p

    def predict_proba(self, X):
        import numpy as np

        return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def gate_inputs(cand, base, n=60):
    import pandas as pd

    y = pd.Series([1.0] * (n // 2) + [0.0] * (n - n // 2))
    return {"y_holdout": y, "X_holdout": y.to_frame("x"), "holdout_model": {"brier": cand},
            "holdout_baseline": {"brier": base}}


def test_gate_pass_and_each_failure(tmp_path):
    a = Agent("offline", "1", tmp_path / "e", tmp_path / "m")
    inc = Fake(0.9)  # incumbent Brier = mean((0.9-y)^2) = 0.41
    assert a._gate(gate_inputs(0.30, 0.35), inc)["passed"]
    g = a._gate(gate_inputs(0.409, 0.5), inc)
    assert not g["passed"] and "does not beat incumbent by margin" in g["reasons"]
    g = a._gate(gate_inputs(0.30, 0.25), inc)
    assert not g["passed"] and g["reasons"] == ["worse than baseline"]
    assert "window too small" in a._gate(gate_inputs(0.1, 0.5, n=10), inc)["reasons"]
    assert a._gate(gate_inputs(0.3, 0.35), None)["passed"]  # nothing serving yet: only the baseline test applies


# ---------- end-to-end adaptation (real training) -----------------------------------------------------
@pytest.fixture(scope="module")
def promoted(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("promo")
    bars = regime(400, 260, 1)
    a = offline_agent(tmp, bars[:400])
    v0 = a.manifest["model_version"]
    k, alive = stream(a, bars, 401, lambda ag: ag.counters["promoted"] >= 1)
    assert k, "no promotion within the scenario"
    return {"dir": tmp / "ev", "agent": a, "v0": v0, "k": k, "alive": alive, "bars": bars}


def test_drift_triggers_retrain_and_promotion(promoted):
    d, a = promoted["dir"], promoted["agent"]
    seq = [e["action"] + ":" + e["outcome"] for e in events(d) if e["action"] in
           ("RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE", "REJECT")]
    first = seq.index("RETRAIN_REQUESTED:REQUESTED")
    assert seq[first + 1] in ("TRAIN:STARTED", "RETRAIN_REQUESTED:BLOCKED_INSUFFICIENT_DATA")
    assert seq[-3:] == ["TRAIN:COMPLETED", "QUALITY_CHECK:PASSED", "PROMOTE:PROMOTED"]
    pr = events(d, "PROMOTE")[-1]
    m = json.loads((d / "model_manifest.json").read_text())
    assert pr["details"]["old_version"] == promoted["v0"] and pr["details"]["new_version"] == m["model_version"]
    assert pr["details"]["serving_model_version"] == a.manifest["model_version"] == m["model_version"] != promoted["v0"]
    assert m["promotion"]["previous_version"] == promoted["v0"] and m["promotion"]["gate"]["passed"]
    assert json.loads((d / "model_manifest.prev.json").read_text())["model_version"] == promoted["v0"]
    qc = events(d, "QUALITY_CHECK")[-1]["details"]
    assert qc["candidate_brier"] < qc["incumbent_brier"] and qc["criteria"]["margin"] == P.GATE_MARGIN
    trig = events(d, "RETRAIN_REQUESTED")[0]["details"]["trigger_evidence_id"]
    assert trig in [e["evidence_id"] for e in events(d, "DRIFT_CHECK")]
    assert promoted["alive"], "retraining must run in the background while events keep being served"


def test_hot_reload_new_model_serves_next_prediction(promoted):
    a, bars, k = promoted["agent"], promoted["bars"], promoted["k"]
    p = a.process_snapshot("next", bars[k]["date"], "2099-01-01", None, bars[:k + 1])
    assert p["model_version"] == a.manifest["model_version"] != promoted["v0"]
    assert p["status"] in ("PREDICTED", "ABSTAINED") and p["trained_through"] <= p["as_of"]


def test_fallback_to_previous_model_when_artifact_corrupt(promoted, tmp_path):
    a = promoted["agent"]
    cur = json.loads((promoted["dir"] / "model_manifest.json").read_text())
    f = a.models_dir / (cur["model_version"] + ".joblib")
    good = f.read_bytes()
    try:
        f.write_bytes(good[:-10] + b"corrupted!")
        assert a.load_model() and a.manifest["model_version"] == promoted["v0"]
        assert any(e["outcome"] == "FELL_BACK_TO_PREVIOUS_MODEL" for e in events(promoted["dir"], "ERROR"))
    finally:
        f.write_bytes(good)
        a.load_model()


@pytest.fixture(scope="module")
def rejected(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rej")
    bars = regime(500, 120, 1)
    a = offline_agent(tmp, bars[:500])
    k, _ = stream(a, bars, 501, lambda ag: ag.counters["rejected"] >= 1)
    assert k, "no rejection within the scenario"
    return {"dir": tmp / "ev", "agent": a}


def test_failing_candidate_is_rejected_and_incumbent_kept(rejected):
    d, a = rejected["dir"], rejected["agent"]
    ev = events(d)
    i = next(n for n, e in enumerate(ev) if e["action"] == "REJECT")
    rj, qc = ev[i], ev[i - 1]
    assert qc["action"] == "QUALITY_CHECK" and qc["outcome"] == "FAILED" and qc["details"]["reasons"]
    assert not qc["details"]["passed"] and rj["details"]["fallback_preserved"]
    served = rj["details"]["serving_version"]
    assert served and served != rj["details"]["candidate_version"]
    assert a.manifest["model_version"] == served == json.loads((d / "model_manifest.json").read_text())["model_version"]
    assert not [e for e in ev[i:] if e["action"] == "PROMOTE"]  # rejection never swaps the serving model
    assert a.counters["rejected"] == 1
    assert (a.models_dir / (rj["details"]["candidate_version"] + ".joblib")).exists()  # candidate kept for provenance


def test_insufficient_labels_blocks_then_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "MIN_NEW_LABELS", 70)
    bars = regime(400, 130, 1)
    a = offline_agent(tmp_path, bars[:400])
    k, _ = stream(a, bars, 401, lambda ag: any(e["action"] == "TRAIN" and e["outcome"] == "STARTED"
                                               for e in events(tmp_path / "ev")))
    seq = [(e["action"], e["outcome"]) for e in events(tmp_path / "ev")
           if e["event_id"] and e["action"] in ("RETRAIN_REQUESTED", "TRAIN")]
    assert seq[0] == ("RETRAIN_REQUESTED", "REQUESTED") and seq[1] == ("RETRAIN_REQUESTED", "BLOCKED_INSUFFICIENT_DATA")
    assert seq.count(("RETRAIN_REQUESTED", "BLOCKED_INSUFFICIENT_DATA")) == 1  # logged once, not every poll
    assert seq[2] == ("TRAIN", "STARTED")
    started = [e for e in events(tmp_path / "ev", "TRAIN") if e["outcome"] == "STARTED"][0]
    assert started["details"]["resumed_after_block"] is True and k


# ---------- replay against the mock -------------------------------------------------------------------
@pytest.fixture
def mock():
    m = MockMarket().start()
    yield m
    m.stop()


def replay_agent(mock, tmp, **kw):
    c = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp / "ev", sleep=lambda s: None, **kw)
    return Agent("replay", mock.roll_no, tmp / "ev", tmp / "models", client=c, sleep=lambda s: None)


def test_replay_lifecycle_one_decision_per_event(mock, tmp_path):
    bars = make_bars(330, seed=2)
    mock.set_waiting(bars[:320])
    a = replay_agent(mock, tmp_path)
    assert a.step() == "WAITING" and a.model is not None
    mock.set_open("evt-1", bars[:321], "2099-01-01")
    assert a.step() == "OPEN" and len(mock.preds) == 1
    posts = [c for c in mock.calls if c == ("POST", "/v1/predictions")]
    assert a.step() == "OPEN" and [c for c in mock.calls if c == ("POST", "/v1/predictions")] == posts  # repeat poll
    p, rc = mock.preds["evt-1"]
    assert p["status"] == "PREDICTED" and p["data_sha256"] == canonical_sha256(bars[:321]) and p["model_sha256"]
    mock.set_closed()
    assert a.step() == "CLOSED" and len(mock.preds) == 1
    mock.set_open("evt-2", bars[:322], "2099-01-01")
    a.step()
    # restart: a fresh agent over the same evidence dir must not re-decide an accepted event
    a2 = replay_agent(mock, tmp_path)
    mock.set_open("evt-2", bars[:322], "2099-01-01")
    n = len(mock.calls)
    a2.step()
    assert [c for c in mock.calls[n:] if c[0] == "POST"] == [] and len(mock.preds) == 2
    mock.set_finished()
    mock.bars = bars[:323]
    mock.as_of = bars[322]["date"]
    assert a.step() == "FINISHED" and a.state["finished"]
    fm = json.loads((tmp_path / "ev" / "final_metrics.json").read_text())
    assert fm["matured"] == 2 and fm["predicted"] == 2
    a.emitter.drain(10)
    acts = {e[0]["action"] for e in mock.evidence.values()}
    assert {"FETCH", "VALIDATE", "DRIFT_CHECK", "PREDICT", "SUBMIT"} <= acts
    assert (tmp_path / "ev" / "agent_receipts.jsonl").exists() and mock.token not in "".join(
        f.read_text(errors="ignore") for f in (tmp_path / "ev").rglob("*.json*"))


def test_replay_malformed_event_abstains_and_evidence_never_blocks_prediction(mock, tmp_path):
    import time

    bars = make_bars(330, seed=3)
    mock.set_waiting(bars[:320])
    a = replay_agent(mock, tmp_path)
    a.step()
    mock.fail("/v1/agent-events", *([503] * 30))  # evidence endpoint down
    mock.set_open("evt-1", corrupt(bars[:321], "neg_volume"), "2099-01-01")
    t = time.monotonic()
    a.step()
    assert time.monotonic() - t < 5 and len(mock.preds) == 1
    p, _ = mock.preds["evt-1"]
    assert (p["status"], p["reason_code"], p["probability_up"]) == ("ABSTAINED", "INVALID_DATA", None)
    assert any(e["action"] == "VALIDATE" and e["outcome"] == "FAILED" for e in events(tmp_path / "ev"))
    assert a.emitter.drain(60)  # evidence is retried in the background and eventually delivered
    assert any(e[0]["action"] == "VALIDATE" and e[0]["outcome"] == "FAILED" for e in mock.evidence.values())


def test_closed_phase_recovers_unacknowledged_receipt(mock, tmp_path):
    bars = make_bars(330, seed=4)
    mock.set_waiting(bars[:320])
    a = replay_agent(mock, tmp_path)
    a.step()
    mock.set_open("evt-1", bars[:321], "2099-01-01")
    mock.fail("/v1/predictions", 429, retry_after=1000)  # server asks to wait past the deadline -> give up, keep payload
    a.step()
    assert a.state["inflight"] == ["evt-1"] and len(mock.preds) == 0
    mock.fail_queue.clear()
    mock.set_closed()
    a.step()  # CLOSED: payload persisted but unacknowledged -> identical retry; server already closed -> 409 final
    assert a.state["inflight"] == [] and any(e["outcome"].startswith("RECOVERY_") for e in events(tmp_path / "ev", "SUBMIT"))


def test_new_session_resets_state_but_same_session_restart_keeps_it(mock, tmp_path):
    bars = make_bars(330, seed=5)
    mock.set_waiting(bars[:320])
    a = replay_agent(mock, tmp_path)
    a.step()
    mock.set_open("evt-1", bars[:321], "2099-01-01")
    a.step()
    mock.set_finished()
    mock.bars, mock.as_of = bars[:322], bars[321]["date"]
    a.step()
    assert a.state["finished"] and a.state["handled"] and a.state["ledger"]
    again = replay_agent(mock, tmp_path)  # restart inside the same session: nothing is forgotten
    assert again.state["finished"] and again.state["handled"] == a.state["handled"]
    mock.session_id = "demo-02"  # next replay session: fresh decisions, same model
    mock.preds.clear()
    c = MarketClient(mock.url, mock.token, mock.roll_no, "demo-02", tmp_path / "ev", sleep=lambda s: None)
    nxt = Agent("replay", mock.roll_no, tmp_path / "ev", tmp_path / "models", client=c, sleep=lambda s: None)
    assert not nxt.state["finished"] and nxt.state["handled"] == {} and nxt.state["ledger"] == []
    assert nxt.manifest["model_version"] == a.manifest["model_version"] and len(nxt.history) == len(a.history)
