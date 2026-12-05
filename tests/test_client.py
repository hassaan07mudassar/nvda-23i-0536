import json

import pytest

from src.client.market_api import (ApiError, AuthError, ConfigError, EventChanged, MarketClient, iso, reconcile,
                                   validate_prediction)
from src.data.validation import canonical_sha256, validate_bars
from tests.mock_server import MockMarket, corrupt, make_bars

H = "a" * 64


@pytest.fixture
def mock():
    m = MockMarket().start()
    yield m
    m.stop()


@pytest.fixture
def sleeps():
    return []


@pytest.fixture
def client(mock, tmp_path, sleeps):
    return MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path, 750, sleep=sleeps.append)


def pred(mock, **kw):
    p = {"schema_version": "1.0", "roll_no": mock.roll_no, "session_id": mock.session_id, "event_id": mock.event_id,
         "symbol": "NVDA", "as_of": mock.as_of, "target_date": mock.next_session, "status": "PREDICTED",
         "direction": "UP", "probability_up": 0.63, "model_version": "nvda-v1", "model_sha256": H,
         "trained_through": "2024-01-01", "data_sha256": H, "drift_detected": False, "reason_code": "OK"}
    p.update(kw)
    return p


def open_event(mock, eid="evt-0001"):
    bars = make_bars(80)
    mock.set_open(eid, bars, "2099-01-01")
    return bars


def deadline(mock):
    return iso(mock.deadline)


def lines(tmp_path, name):
    return [json.loads(x) for x in (tmp_path / name).read_text(encoding="utf-8").splitlines()]


def test_phases_and_unknown_keys(mock, client):
    mock.set_waiting(make_bars(60))
    s = client.get_session()
    assert s["phase"] == "WAITING" and s["event_id"] is None and "evidence_deadline_utc" in s
    bars, _ = client.get_bars(s)  # warm-up snapshot with null event_id/as_of
    assert len(bars) == 60
    open_event(mock)
    assert client.get_session()["phase"] == "OPEN"
    mock.set_closed()
    assert client.get_session()["phase"] == "CLOSED"
    mock.set_finished()
    s = client.get_session()
    assert s["phase"] == "FINISHED" and s["event_id"] is None and s["as_of"]


def test_bars_identity_and_archive(mock, client, tmp_path):
    open_event(mock)
    s = client.get_session()
    bars, path = client.get_bars(s)
    assert json.loads(path.read_text(encoding="utf-8"))["event_id"] == "evt-0001"
    mock.set_open("evt-0002", make_bars(81), "2099-01-02")  # event changed between requests
    with pytest.raises(EventChanged):
        client.get_bars(s)
    # first archived copy is never overwritten, even if a later fetch of the same event differs
    first = path.read_text(encoding="utf-8")
    mock.set_open("evt-0001", corrupt(make_bars(80), "null_close"), "2099-01-01")
    client.get_bars(client.get_session())
    assert path.read_text(encoding="utf-8") == first


def test_reconcile_no_duplicates_and_repair():
    hist = make_bars(80)
    snap = [dict(b) for b in hist[40:]]
    snap[3]["close"] = hist[43]["close"] + 0.001  # repaired earlier bar in the new snapshot
    snap[3]["high"] = hist[43]["high"]
    out = reconcile(hist, snap)
    assert [b["date"] for b in out] == [b["date"] for b in hist] and out[43]["close"] == snap[3]["close"]
    assert validate_bars(out) == []
    bad = reconcile(hist, corrupt(hist[40:], "dup_date"))
    assert {e["code"] for e in validate_bars(bad)} == {"DUPLICATE_DATE"}  # reported, not repaired
    assert reconcile(hist, []) == []  # nothing fabricated from history


def test_malformed_and_shifted_bars_flow_through(mock, client):
    for kind, code in [("null_close", "BAD_PRICE"), ("neg_volume", "BAD_VOLUME"), ("bad_ohlc", "BAD_OHLC")]:
        mock.set_open("evt-x", corrupt(make_bars(80), kind), "2099-01-01")
        bars, _ = client.get_bars(client.get_session())
        assert code in {e["code"] for e in validate_bars(bars)}
    shifted = make_bars(120, shift_at=80)
    assert validate_bars(shifted) == []
    assert shifted[-1]["volume"] > 4 * shifted[10]["volume"]


def test_submit_201_then_idempotent_200(mock, client, tmp_path):
    open_event(mock)
    r = client.submit_prediction(pred(mock), deadline(mock))
    assert r["status"] == "ACCEPTED" and r["http_status"] == 201
    # restart: new client, stored decision wins and no new request is made
    n = len(mock.calls)
    c2 = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path)
    r2 = c2.submit_prediction(pred(mock, probability_up=0.1, direction="DOWN"), deadline(mock))
    assert r2["receipt"] == r["receipt"] and len(mock.calls) == n


def test_server_200_on_identical_retry(mock, tmp_path):
    open_event(mock)
    a = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path / "a")
    b = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path / "b")  # lost local state
    r1 = a.submit_prediction(pred(mock), deadline(mock))
    r2 = b.submit_prediction(pred(mock), deadline(mock))
    assert (r1["http_status"], r2["http_status"]) == (201, 200) and r1["receipt"] == r2["receipt"]
    r3 = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path / "c").submit_prediction(
        pred(mock, probability_up=0.2, direction="DOWN"), deadline(mock))
    assert r3["status"] == "CONFLICT" and r3["http_status"] == 409


def test_transient_retries_same_payload(mock, client, tmp_path, sleeps):
    open_event(mock)
    mock.fail("/v1/predictions", 503, 429, 503, retry_after=None)
    mock.fail_queue["/v1/predictions"][1] = (429, 2)
    r = client.submit_prediction(pred(mock), deadline(mock))
    assert r["status"] == "ACCEPTED"
    log = lines(tmp_path, "predictions.jsonl")
    assert [x["attempt_no"] for x in log] == [1, 2, 3, 4]
    assert [x["http_status"] for x in log] == [503, 429, 503, 201]
    assert all(x["payload"] == log[0]["payload"] for x in log)
    assert sleeps[1] == 2  # Retry-After honoured
    assert set(log[0]) == {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload",
                           "http_status", "receipt", "error"} and log[-1]["receipt"]["status"] == "ACCEPTED"


def test_gives_up_at_deadline_and_payload_persisted(mock, client, tmp_path, sleeps):
    open_event(mock)
    mock.fail("/v1/predictions", 429, retry_after=1000)  # wait would overrun the deadline
    r = client.submit_prediction(pred(mock), deadline(mock))
    assert r["status"] == "DEADLINE" and sleeps == []
    assert json.loads((tmp_path / "pending" / mock.session_id / "evt-0001.json").read_text())["payload"]["event_id"] == "evt-0001"


def test_persisted_before_send_on_transport_error(mock, tmp_path):
    mock.set_open("evt-0001", make_bars(80), "2099-01-01", deadline_in=2)
    dl, url = deadline(mock), mock.url
    mock.stop()
    c = MarketClient(url, mock.token, mock.roll_no, mock.session_id, tmp_path, sleep=lambda s: None, timeout=0.5)
    r = c.submit_prediction(pred(mock), dl)
    assert r["status"] == "DEADLINE"
    st = json.loads((tmp_path / "pending" / mock.session_id / "evt-0001.json").read_text())
    assert st["receipt"] is None and st["payload"]["probability_up"] == 0.63
    assert lines(tmp_path, "predictions.jsonl")[0]["http_status"] is None


@pytest.mark.parametrize("kw,status,code", [({"token": "wrong"}, "AUTH_ERROR", 401), ({"roll": "99X"}, "AUTH_ERROR", 403)])
def test_auth_errors_not_retried(mock, tmp_path, sleeps, kw, status, code):
    open_event(mock)
    c = MarketClient(mock.url, kw.get("token", mock.token), kw.get("roll", mock.roll_no), mock.session_id, tmp_path,
                     sleep=sleeps.append)
    p = pred(mock, roll_no=kw.get("roll", mock.roll_no))
    r = c.submit_prediction(p, deadline(mock))
    assert (r["status"], r["http_status"]) == (status, code) and len(lines(tmp_path, "predictions.jsonl")) == 1


def test_closed_event_409_and_get_auth(mock, client, tmp_path):
    open_event(mock)
    mock.set_closed()
    r = client.submit_prediction(pred(mock), deadline(mock))
    assert (r["status"], r["http_status"]) == ("CONFLICT", 409)
    bad = MarketClient(mock.url, "nope", mock.roll_no, mock.session_id, tmp_path / "x")
    with pytest.raises(AuthError):
        bad.get_session()


def test_422_from_server_is_contract_error(mock, client):
    open_event(mock)
    mock.fail("/v1/predictions", 422)
    r = client.submit_prediction(pred(mock), deadline(mock))
    assert r["status"] == "CONTRACT_ERROR"


def test_prediction_contract_validation(mock):
    open_event(mock)
    validate_prediction(pred(mock))
    for bad in [pred(mock, status="MISSED"), pred(mock, probability_up=1.2), pred(mock, probability_up=float("nan")),
                pred(mock, direction="DOWN"), pred(mock, model_sha256="XYZ"), pred(mock, trained_through="2099-01-01"),
                pred(mock, schema_version="2.0"), pred(mock, drift_detected="no"),
                pred(mock, status="ABSTAINED", reason_code="OK", direction=None, probability_up=None)]:
        with pytest.raises(ValueError):
            validate_prediction(bad)
    for reason in ["INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"]:
        validate_prediction(pred(mock, status="ABSTAINED", reason_code=reason, direction=None, probability_up=None,
                                 model_version=None, model_sha256=None, trained_through=None))
    validate_prediction(pred(mock, status="ABSTAINED", reason_code="INVALID_DATA", direction=None,
                             probability_up=None, data_sha256=None))
    with pytest.raises(ValueError):
        validate_prediction(pred(mock, status="ABSTAINED", reason_code="DRIFT_UNSAFE", direction=None,
                                 probability_up=None, data_sha256=None))


def test_abstention_accepted_by_server(mock, client):
    open_event(mock)
    p = pred(mock, status="ABSTAINED", reason_code="INVALID_DATA", direction=None, probability_up=None,
             model_version=None, model_sha256=None, trained_through=None, data_sha256=None)
    assert client.submit_prediction(p, deadline(mock))["status"] == "ACCEPTED"


def test_real_data_hash_in_payload(mock, client):
    bars = open_event(mock)
    p = pred(mock, data_sha256=canonical_sha256(bars))
    assert client.submit_prediction(p, deadline(mock))["http_status"] == 201


def test_evidence_delivery_logs_and_idempotence(mock, client, tmp_path):
    open_event(mock)
    e = client.make_evidence("evt-0001", "DRIFT_CHECK", "DETECTED", "nvda-v1", {"statistic": 0.31, "threshold": 0.2},
                             evidence_id="e1-drift")
    client.log_event(e)
    assert client.send_evidence(e)["http_status"] == 201
    assert client.send_evidence(e)["status"] == "ACCEPTED"  # stored receipt, no resend
    # same id, same payload via a fresh client -> server 200 original receipt; changed payload -> 409
    c2 = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path / "2")
    assert c2.send_evidence(e)["http_status"] == 200
    e2 = dict(e, outcome="CLEAR")
    c3 = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path / "3")
    assert c3.send_evidence(e2)["status"] == "CONFLICT"
    assert set(lines(tmp_path, "agent_events.jsonl")[0]) >= {"timestamp_utc", "roll_no", "session_id", "event_id",
                                                           "action", "outcome", "model_version", "details"}
    rc = lines(tmp_path, "agent_receipts.jsonl")
    assert set(rc[0]) == {"timestamp_utc", "payload", "http_status", "receipt", "error"} and rc[0]["receipt"]


def test_evidence_validation_and_transient(mock, client, tmp_path):
    open_event(mock)
    for kw in [dict(action="MISSED"), dict(action="ERROR", outcome=""), dict(action="ERROR", evidence_id="x" * 129),
               dict(action="ERROR", details={"blob": "x" * 70000}), dict(action="ERROR", details=[1])]:
        with pytest.raises(ValueError):
            client.make_evidence("evt-0001", **{"outcome": "FAILED", **kw})
    mock.fail("/v1/agent-events", 503)
    e = client.make_evidence(None, "ERROR", "FAILED")  # session-level (null event_id)
    assert client.send_evidence(e)["status"] == "ACCEPTED"
    assert [x["http_status"] for x in lines(tmp_path, "agent_receipts.jsonl")] == [503, 201]


def test_no_token_in_evidence_files_and_config(mock, client, tmp_path):
    open_event(mock)
    mock.fail("/v1/predictions", 503)
    client.submit_prediction(pred(mock), deadline(mock))
    for f in tmp_path.rglob("*"):
        if f.is_file():
            assert mock.token not in f.read_text(encoding="utf-8")
    env = {"DATA_MODE": "replay", "ROLL_NO": "23I-0536", "MARKET_API_URL": mock.url, "MARKET_API_TOKEN": "t",
           "SESSION_ID": "demo-01", "EVIDENCE_PATH": str(tmp_path / "e")}
    assert MarketClient.from_env(env).roll_no == "23I-0536"
    for bad in [{**env, "DATA_MODE": "offline"}, {**env, "MARKET_API_TOKEN": ""}, {**env, "BARS_LIMIT": "0"},
                {**env, "BARS_LIMIT": "x"}]:
        with pytest.raises(ConfigError):
            MarketClient.from_env(bad)


def test_new_session_reusing_event_id_is_sent_not_answered_from_old_receipt(mock, tmp_path):
    open_event(mock)
    a = MarketClient(mock.url, mock.token, mock.roll_no, mock.session_id, tmp_path, sleep=lambda s: None)
    assert a.submit_prediction(pred(mock), deadline(mock))["http_status"] == 201
    mock.session_id = "second-session"  # same event id, new session, same evidence directory
    mock.preds.clear()
    open_event(mock)
    b = MarketClient(mock.url, mock.token, mock.roll_no, "second-session", tmp_path, sleep=lambda s: None)
    assert b.stored("evt-0001") is None
    assert b.submit_prediction(pred(mock), deadline(mock))["http_status"] == 201
