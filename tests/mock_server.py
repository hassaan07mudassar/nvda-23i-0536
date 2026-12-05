"""Local mock of the instructor API (contract v1 + v2 evidence). Stdlib only; runs in a thread."""
import json
import threading
import uuid
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pandas as pd

PRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
             "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
             "drift_detected", "reason_code"}
EVID_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "evidence_id", "timestamp_utc", "action",
             "outcome", "model_version", "details"}


def make_bars(n=80, start="2024-01-02", seed=0, shift_at=None):
    """Synthetic NVDA-like bars on business days. From index `shift_at`: volatility x4, volume x5."""
    rng = np.random.default_rng(seed)
    vol = np.where(np.arange(n) >= (shift_at if shift_at is not None else n + 1), 0.08, 0.02)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * vol))
    v = (1_000_000 * np.where(np.arange(n) >= (shift_at if shift_at is not None else n + 1), 5, 1)).astype(int)
    dates = pd.bdate_range(start, periods=n).strftime("%Y-%m-%d")
    return [{"date": d, "open": float(c[i]), "high": float(c[i] * 1.01), "low": float(c[i] * 0.99),
             "close": float(c[i]), "volume": int(v[i] + i)} for i, d in enumerate(dates)]


def corrupt(bars, kind, idx=-1):
    """Return a copy with one deliberately malformed bar: null_close | dup_date | neg_volume | bad_ohlc."""
    b = [dict(x) for x in bars]
    i = idx % len(b)
    if kind == "null_close":
        b[i]["close"] = None
    elif kind == "dup_date":
        b.insert(i, dict(b[i - 1]))
    elif kind == "neg_volume":
        b[i]["volume"] = -5
    elif kind == "bad_ohlc":
        b[i]["high"] = b[i]["low"] * 0.5
    else:
        raise ValueError(kind)
    return b


class MockMarket:
    def __init__(self, roll_no="23I-0536", token="secret-token", session_id="demo-01", host="127.0.0.1", port=0):
        self.roll_no, self.token, self.session_id = roll_no, token, session_id
        self.phase, self.event_id, self.as_of, self.next_session = "WAITING", None, None, None
        self.deadline = None
        self.evidence_deadline_utc = None
        self.bars = []
        self.preds, self.evidence = {}, {}          # key -> (payload, receipt)
        self.calls = []                            # (method, path)
        self.fail_queue = {}                       # path -> [(status, retry_after)]
        self.lock = threading.Lock()
        mock = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _reply(self, status, body, headers=None):
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in (headers or {}).items():
                    self.send_header(k, str(v))
                self.end_headers()
                self.wfile.write(data)

            def _handle(self, method):
                path = self.path.split("?")[0]
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n else b""
                with mock.lock:
                    mock.calls.append((method, path))
                    status, body, hdr = mock.route(method, path, self.path, self.headers, raw)
                self._reply(status, body, hdr)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        self.server = ThreadingHTTPServer((host, port), H)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    # ---- lifecycle / scenario control ------------------------------------------------------------
    @property
    def url(self):
        return f"http://127.0.0.1:{self.server.server_port}"

    def start(self):
        self.thread.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    def now(self):
        return datetime.now(timezone.utc)

    def set_waiting(self, bars):
        self.phase, self.event_id, self.as_of, self.next_session, self.deadline, self.bars = \
            "WAITING", None, None, None, None, bars

    def set_open(self, event_id, bars, next_session, deadline_in=90):
        self.phase, self.event_id, self.as_of, self.next_session = "OPEN", event_id, bars[-1]["date"], next_session
        self.deadline, self.bars = self.now() + timedelta(seconds=deadline_in), bars

    def set_closed(self):
        self.phase = "CLOSED"

    def set_finished(self):
        self.phase, self.event_id, self.next_session, self.deadline = "FINISHED", None, None, None

    def fail(self, path, *statuses, retry_after=None):
        """Next requests to `path` return these statuses (e.g. 503, 429) before behaving normally."""
        self.fail_queue.setdefault(path, []).extend((s, retry_after) for s in statuses)

    # ---- routing ---------------------------------------------------------------------------------
    def route(self, method, path, full, headers, raw):
        if headers.get("Authorization") != f"Bearer {self.token}":
            return 401, {"error_code": "UNAUTHORIZED", "message": "bad token"}, {}
        q = self.fail_queue.get(path)
        if q:
            s, ra = q.pop(0)
            return s, {"error_code": "TRANSIENT", "message": "injected"}, ({"Retry-After": ra} if ra is not None else {})
        if method == "GET" and path == "/v1/session":
            return 200, {"session_id": self.session_id, "symbol": "NVDA", "mode": "REPLAY", "phase": self.phase,
                         "as_of": self.as_of, "next_session": self.next_session, "event_id": self.event_id,
                         "deadline_utc": self.deadline.strftime("%Y-%m-%dT%H:%M:%SZ") if self.deadline else None,
                         "poll_seconds": 5, "evidence_deadline_utc": self.evidence_deadline_utc,
                         "unknown_future_key": 1}, {}
        if method == "GET" and path == "/v1/bars":
            limit = int(full.split("limit=")[1].split("&")[0]) if "limit=" in full else 750
            return 200, {"session_id": self.session_id, "event_id": self.event_id, "as_of": self.as_of,
                         "bars": self.bars[-limit:]}, {}
        if method == "POST" and path == "/v1/predictions":
            return self._post(raw, PRED_KEYS, "event_id", self.preds, is_pred=True)
        if method == "POST" and path == "/v1/agent-events":
            return self._post(raw, EVID_KEYS, "evidence_id", self.evidence, is_pred=False)
        return 404, {"error_code": "NOT_FOUND", "message": path}, {}

    def _post(self, raw, keys, id_field, store, is_pred):
        if len(raw) > 64 * 1024:
            return 413, {"error_code": "TOO_LARGE", "message": "body too large"}, {}
        try:
            p = json.loads(raw)
        except ValueError:
            return 422, {"error_code": "BAD_JSON", "message": "invalid json"}, {}
        if not isinstance(p, dict) or set(p) != keys or p["schema_version"] != "1.0":
            return 422, {"error_code": "BAD_SCHEMA", "message": "schema"}, {}
        if is_pred and (p["status"] not in ("PREDICTED", "ABSTAINED")):
            return 422, {"error_code": "BAD_STATUS", "message": str(p["status"])}, {}
        if not is_pred and (not p["evidence_id"] or len(p["evidence_id"]) > 128 or not isinstance(p["details"], dict)):
            return 422, {"error_code": "BAD_EVIDENCE", "message": "evidence"}, {}
        if p["roll_no"] != self.roll_no or p["session_id"] != self.session_id:
            return 403, {"error_code": "IDENTITY_MISMATCH", "message": "identity"}, {}
        key = p[id_field]
        if key in store:
            old, receipt = store[key]
            if old == p:
                return 200, receipt, {}
            return 409, {"error_code": "CONFLICT", "message": "conflicting resubmission"}, {}
        if is_pred and (self.phase != "OPEN" or p["event_id"] != self.event_id or self.now() > self.deadline):
            return 409, {"error_code": "CLOSED_OR_STALE", "message": "event closed/stale"}, {}
        receipt = {"receipt_id": uuid.uuid4().hex, "accepted_at": self.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
                   "status": "ACCEPTED"}
        store[key] = (p, receipt)
        return 201, receipt, {}
