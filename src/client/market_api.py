import json
import math
import os
import re
import time
import uuid
from collections import namedtuple
from datetime import datetime, timezone
from pathlib import Path

import requests

SCHEMA = "1.0"
REASONS = {"INVALID_DATA", "INSUFFICIENT_DATA", "MODEL_UNAVAILABLE", "DRIFT_UNSAFE"}
ACTIONS = {"FETCH", "VALIDATE", "DRIFT_CHECK", "RETRAIN_REQUESTED", "TRAIN", "QUALITY_CHECK", "PROMOTE",
           "REJECT", "PREDICT", "SUBMIT", "ABSTAIN", "ERROR"}
PRED_KEYS = {"schema_version", "roll_no", "session_id", "event_id", "symbol", "as_of", "target_date", "status",
             "direction", "probability_up", "model_version", "model_sha256", "trained_through", "data_sha256",
             "drift_detected", "reason_code"}
MAX_EVIDENCE_BYTES = 64 * 1024
_HEX64 = re.compile(r"^[0-9a-f]{64}$")

Resp = namedtuple("Resp", "status body raw retry_after error")


class ConfigError(Exception):
    pass


class AuthError(Exception):
    pass


class EventChanged(Exception):
    pass


class ApiError(Exception):
    def __init__(self, msg="", retry_after=None):
        super().__init__(msg)
        self.retry_after = retry_after  # seconds from a Retry-After header, if the server sent one


def utc_now():
    return datetime.now(timezone.utc)


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def _safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]", "_", str(name))


def _write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def validate_prediction(p):
    """Raise ValueError unless p is a well-formed v1.0 envelope. MISSED is never allowed."""
    if not isinstance(p, dict) or set(p) != PRED_KEYS:
        raise ValueError(f"prediction keys must be exactly {sorted(PRED_KEYS)}")
    if p["schema_version"] != SCHEMA or p["symbol"] != "NVDA" or not isinstance(p["roll_no"], str) or not p["roll_no"]:
        raise ValueError("bad schema_version/symbol/roll_no")
    if not isinstance(p["drift_detected"], bool):
        raise ValueError("drift_detected must be boolean")
    if p["status"] == "PREDICTED":
        pr = p["probability_up"]
        if isinstance(pr, bool) or not isinstance(pr, (int, float)) or not math.isfinite(pr) or not 0 <= pr <= 1:
            raise ValueError("probability_up must be finite in [0,1]")
        if p["direction"] != ("UP" if pr > 0.5 else "DOWN"):
            raise ValueError("direction inconsistent with probability_up")
        if p["reason_code"] != "OK":
            raise ValueError("PREDICTED requires reason_code OK")
        for k in ("model_sha256", "data_sha256"):
            if not isinstance(p[k], str) or not _HEX64.match(p[k]):
                raise ValueError(f"{k} must be lowercase sha256 hex")
        if not p["model_version"] or not p["trained_through"] or p["trained_through"] > p["as_of"]:
            raise ValueError("model_version required and trained_through must be <= as_of")
    elif p["status"] == "ABSTAINED":
        if p["direction"] is not None or p["probability_up"] is not None:
            raise ValueError("ABSTAINED requires null direction and probability_up")
        if p["reason_code"] not in REASONS:
            raise ValueError(f"reason_code must be one of {sorted(REASONS)}")
        if p["data_sha256"] is None and p["reason_code"] != "INVALID_DATA":
            raise ValueError("data_sha256 may be null only for INVALID_DATA")
        if p["data_sha256"] is not None and not _HEX64.match(str(p["data_sha256"])):
            raise ValueError("data_sha256 must be lowercase sha256 hex")
    else:
        raise ValueError(f"status must be PREDICTED or ABSTAINED, got {p['status']!r}")
    json.dumps(p, allow_nan=False)


def reconcile(history, snapshot):
    """Latest snapshot is authoritative for the dates it covers. Earlier valid history is kept only for
    dates before the snapshot's first date; nothing is merged by appending, so no duplicates appear."""
    firsts = [b["date"] for b in snapshot if isinstance(b, dict) and isinstance(b.get("date"), str)]
    if not firsts:
        return list(snapshot)
    start = min(firsts)
    return [b for b in history if b["date"] < start] + list(snapshot)


def make_evidence(roll_no, session_id, event_id, action, outcome, model_version=None, details=None,
                  evidence_id=None, now=utc_now):
    e = {"schema_version": SCHEMA, "roll_no": str(roll_no), "session_id": session_id,
         "event_id": event_id, "evidence_id": evidence_id or f"{_safe(event_id or 'session')}-{action.lower()}-{uuid.uuid4().hex[:8]}",
         "timestamp_utc": iso(now()), "action": action, "outcome": outcome,
         "model_version": model_version, "details": {} if details is None else details}
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}")
    if not isinstance(outcome, str) or not outcome or not 0 < len(e["evidence_id"]) <= 128:
        raise ValueError("outcome and evidence_id must be nonempty; evidence_id <= 128 chars")
    if not isinstance(e["details"], dict) or (model_version is not None and not isinstance(model_version, str)):
        raise ValueError("details must be an object; model_version a string or null")
    if len(json.dumps(e, ensure_ascii=False, allow_nan=False).encode("utf-8")) > MAX_EVIDENCE_BYTES:
        raise ValueError("evidence exceeds 64 KiB")
    return e


class MarketClient:
    def __init__(self, base_url, token, roll_no, session_id, evidence_path, bars_limit=750, timeout=5,
                 sleep=time.sleep, now=utc_now):
        self.base, self._token, self.roll_no, self.session_id = base_url.rstrip("/"), token, str(roll_no), session_id
        self.limit, self.timeout, self.sleep, self.now = bars_limit, timeout, sleep, now
        self.dir = Path(evidence_path)
        for d in ("snapshots", "pending", "evidence_pending"):
            (self.dir / d).mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls, env=os.environ, **kw):
        if env.get("DATA_MODE", "offline") != "replay":
            raise ConfigError("central API is only available with DATA_MODE=replay")
        miss = [k for k in ("ROLL_NO", "MARKET_API_URL", "MARKET_API_TOKEN", "SESSION_ID") if not env.get(k)]
        if miss:
            raise ConfigError(f"replay mode requires: {', '.join(miss)}")
        try:
            limit = int(env.get("BARS_LIMIT", "750"))
        except ValueError:
            raise ConfigError("BARS_LIMIT must be an integer")
        if not 1 <= limit <= 1500:
            raise ConfigError("BARS_LIMIT must be in 1..1500")
        return cls(env["MARKET_API_URL"], env["MARKET_API_TOKEN"], env["ROLL_NO"], env["SESSION_ID"],
                   env.get("EVIDENCE_PATH", "/evidence"), limit, **kw)

    # ---- transport -------------------------------------------------------------------------------
    def _scrub(self, s):
        return s.replace(self._token, "***") if self._token else s

    def _send(self, method, path, body=None):
        h = {"Authorization": f"Bearer {self._token}"}
        if method == "POST":
            h["Content-Type"] = "application/json"
        try:
            r = requests.request(method, self.base + path, headers=h, json=body, timeout=self.timeout)
        except requests.RequestException as e:
            return Resp(None, None, None, None, self._scrub(f"{type(e).__name__}: {e}"))
        try:
            parsed = r.json()
        except ValueError:
            parsed = None
        try:
            ra = float(r.headers["Retry-After"])
        except (KeyError, ValueError):
            ra = None
        return Resp(r.status_code, parsed, r.text, ra, None)

    def _append(self, name, obj):
        with open(self.dir / name, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")

    # ---- reads -----------------------------------------------------------------------------------
    def get_session(self):
        r = self._send("GET", "/v1/session")
        if r.status in (401, 403):
            raise AuthError(f"HTTP {r.status} on /v1/session")
        if r.status != 200 or not isinstance(r.body, dict) or "phase" not in r.body:
            raise ApiError(r.error or f"HTTP {r.status} on /v1/session", r.retry_after)
        if r.body.get("session_id") != self.session_id:
            raise ApiError("server session_id does not match configured SESSION_ID")
        return r.body

    def get_bars(self, session):
        """Fetch bars, verify identity against `session`, archive the raw snapshot (first copy per event is
        never overwritten). Returns (bars, archive_path). Raises EventChanged so the caller re-polls."""
        r = self._send("GET", f"/v1/bars?limit={self.limit}")
        if r.status in (401, 403):
            raise AuthError(f"HTTP {r.status} on /v1/bars")
        if r.status != 200 or not isinstance(r.body, dict) or not isinstance(r.body.get("bars"), list):
            raise ApiError(r.error or f"HTTP {r.status} on /v1/bars", r.retry_after)
        for k in ("session_id", "event_id", "as_of"):
            if r.body.get(k) != session.get(k):
                raise EventChanged(f"bars {k}={r.body.get(k)!r} != session {k}={session.get(k)!r}")
        path = self.dir / "snapshots" / f"{_safe(session.get('event_id') or 'warmup')}.json"
        try:
            with open(path, "x", encoding="utf-8") as f:
                f.write(r.raw)
        except FileExistsError:
            pass
        return r.body["bars"], path

    # ---- delivery with durable pre-send persistence ----------------------------------------------
    def _deliver(self, path, payload, store, log, until, max_attempts):
        if store.exists():
            rec = json.loads(store.read_text(encoding="utf-8"))
        else:
            rec = {"payload": payload, "receipt": None, "attempts": 0, "final": None}
            _write_json(store, rec)  # persisted BEFORE the first send
        if rec["receipt"]:
            return {"status": "ACCEPTED", "http_status": None, "receipt": rec["receipt"]}
        if rec["final"]:
            return rec["final"]
        payload = rec["payload"]
        while True:
            rec["attempts"] += 1
            n = rec["attempts"]
            r = self._send("POST", path, payload)
            ok = r.status in (200, 201) and isinstance(r.body, dict) and r.body.get("receipt_id") \
                and r.body.get("status") == "ACCEPTED"
            err = None if ok else (r.error or (f"HTTP {r.status} {r.body.get('error_code')}: {r.body.get('message')}"
                                               if isinstance(r.body, dict) else f"HTTP {r.status}"))
            log(n, payload, r.status, r.body if ok else None, err)
            if ok:
                rec["receipt"] = r.body
                _write_json(store, rec)
                return {"status": "ACCEPTED", "http_status": r.status, "receipt": r.body}
            final = {401: "AUTH_ERROR", 403: "AUTH_ERROR", 409: "CONFLICT", 422: "CONTRACT_ERROR",
                     413: "CONTRACT_ERROR"}.get(r.status)
            if final is None and r.status is not None and 400 <= r.status < 500 and r.status != 429:
                final = "REJECTED"
            if final:
                rec["final"] = {"status": final, "http_status": r.status, "receipt": None}
                _write_json(store, rec)
                return rec["final"]
            _write_json(store, rec)
            wait = r.retry_after if r.retry_after is not None else min(0.5 * 2 ** (n - 1), 5)
            if (until and self.now().timestamp() + wait >= until.timestamp()) or (not until and n >= max_attempts):
                return {"status": "DEADLINE", "http_status": r.status, "receipt": None}
            self.sleep(wait)

    def submit_prediction(self, payload, deadline_utc):
        """Persist then POST the exact envelope; retry the same payload on transient failures until the deadline.
        If this event already has a stored decision, that stored payload/receipt wins."""
        store = self._pending(payload.get("event_id"))
        if not store.exists():
            validate_prediction(payload)
            if payload["roll_no"] != self.roll_no or payload["session_id"] != self.session_id:
                raise ValueError("payload identity does not match client configuration")
        def log(n, pl, st, rc, err):
            self._append("predictions.jsonl", {"timestamp_utc": iso(self.now()), "roll_no": self.roll_no,
                         "session_id": self.session_id, "event_id": pl["event_id"], "attempt_no": n,
                         "payload": pl, "http_status": st, "receipt": rc, "error": err})
        return self._deliver("/v1/predictions", payload, store, log, parse_utc(deadline_utc), 1000)

    # ---- evidence --------------------------------------------------------------------------------
    def make_evidence(self, event_id, action, outcome, model_version=None, details=None, evidence_id=None):
        return make_evidence(self.roll_no, self.session_id, event_id, action, outcome, model_version, details,
                             evidence_id, self.now)

    def _pending(self, event_id):
        """Decisions are keyed by session AND event, so a new session reusing evt-0001 is never answered from an old one."""
        return self.dir / "pending" / _safe(self.session_id) / f"{_safe(event_id)}.json"

    def stored(self, event_id):
        p = self._pending(event_id)
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def log_event(self, evidence):
        """Local trace only (used offline, and before any central delivery)."""
        self._append("agent_events.jsonl", evidence)

    def send_evidence(self, evidence, until=None, max_attempts=5):
        """Deliver an envelope from make_evidence(); `until` is an RFC3339 cutoff (e.g. evidence_deadline_utc)."""
        store = self.dir / "evidence_pending" / f"{_safe(evidence['evidence_id'])}.json"
        def log(n, pl, st, rc, err):
            self._append("agent_receipts.jsonl", {"timestamp_utc": iso(self.now()), "payload": pl,
                         "http_status": st, "receipt": rc, "error": err})
        return self._deliver("/v1/agent-events", evidence, store, log, parse_utc(until) if until else None, max_attempts)
