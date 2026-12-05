import json
import os
import shutil
import threading
import time
import uuid
from bisect import bisect_left
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from src import metrics as M
from src import policy as P
from src.agent.events import Emitter
from src.notify import Notifier
from src.client.market_api import (ApiError, AuthError, ConfigError, EventChanged, MarketClient, iso, parse_utc,
                                   reconcile, utc_now)
from src.data.prep import load_bars
from src.data.validation import canonical_sha256, validate_bars
from src.ml import drift
from src.ml.features import build_dataset
from src.ml.train import direction, fit_and_evaluate, log_candidate, sha256_file, tag_run, train_and_register, write_manifest

FINAL = {"ACCEPTED", "AUTH_ERROR", "CONFLICT", "CONTRACT_ERROR", "REJECTED"}


def _write_json(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


class Agent:
    """Deterministic policy agent. Tools: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK,
    PROMOTE, REJECT, PREDICT, SUBMIT, ABSTAIN, ERROR. Every tool call is traced via Emitter."""

    def __init__(self, mode, roll_no, evidence_path, models_path, client=None, dataset_path=None, poll_seconds=5,
                 now=utc_now, sleep=time.sleep):
        if mode not in ("offline", "replay"):
            raise ConfigError("DATA_MODE must be offline or replay")
        if (mode == "replay") != (client is not None):
            raise ConfigError("replay mode requires a MarketClient; offline mode must not have one")
        self.mode, self.roll_no, self.client, self.now, self.sleep = mode, str(roll_no), client, now, sleep
        self.dir, self.models_dir, self.poll = Path(evidence_path), Path(models_path), poll_seconds
        (self.dir / "state").mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.extra_wait = 0  # seconds the server asked us to back off (Retry-After on a poll)
        self.run_id, self._seq, self.thread = uuid.uuid4().hex[:6], {}, None
        self.notifier = Notifier(self.dir / "webhooks.json")
        self.emitter = Emitter(self.dir, self.roll_no, client.session_id if client else None, client, now)
        self.state = self._load("agent_state.json", {"handled": {}, "inflight": [], "drift_detected": False,
                                                    "pending_retrain": None, "last_attempt_bars": -10 ** 9,
                                                    "ledger": [], "finished": False})
        sid = client.session_id if client else None
        if self.state.get("session_id") != sid:  # a new replay session starts clean; the model and history carry over
            self.state.update(handled={}, inflight=[], drift_detected=False, pending_retrain=None, ledger=[],
                              finished=False, last_payload=None, session_id=sid)
        self.history = self._load("history.json", None)
        if self.history is None:
            self.history = []
            if dataset_path and Path(dataset_path).exists():
                d = load_bars(dataset_path)
                self.history = d if not validate_bars(d) else []
        self.counters = {"predicted": 0, "abstained": 0, "validation_failures": 0, "submission_failures": 0,
                         "promoted": 0, "rejected": 0, "failed": 0}
        self.status = {"roll_no": self.roll_no, "last_event_id": None, "state": "STARTING", "last_action": None,
                       "model_version": None, "drift_detected": None, "last_receipt_id": None}
        self.model = self.manifest = None
        self.load_model()

    @classmethod
    def from_env(cls, env=os.environ, **kw):
        mode = env.get("DATA_MODE", "offline")
        if not env.get("ROLL_NO"):
            raise ConfigError("ROLL_NO is required")
        ev = env.get("EVIDENCE_PATH", "evidence")
        client = MarketClient.from_env({**env, "EVIDENCE_PATH": ev}) if mode == "replay" else None  # fails fast
        return cls(mode, env["ROLL_NO"], ev, env.get("MODELS_PATH", "models"), client, env.get("DATASET_PATH"),
                   float(env.get("POLL_SECONDS", "5")), **kw)

    # ---- persistence ------------------------------------------------------------------------------
    def _load(self, name, default):
        p = self.dir / "state" / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default

    def _save(self):
        with self.lock:
            _write_json(self.dir / "state" / "agent_state.json", self.state)
            _write_json(self.dir / "state" / "history.json", self.history)

    def _bump(self, key):
        self.counters[key] += 1
        M.COUNTER_METRICS[key].inc()

    def emit(self, event_id, action, outcome, details=None):
        with self.lock:
            self._seq[event_id] = n = self._seq.get(event_id, 0) + 1
        mv = self.manifest["model_version"] if self.manifest else None
        eid = f"{event_id or 'session'}-{self.run_id}-{n:03d}-{action.lower()}"
        e = self.emitter.emit(event_id, action, outcome, mv, json.loads(json.dumps(details or {}, default=float)), eid)
        self.status.update(last_action=action, model_version=mv)
        return e

    # ---- model lifecycle --------------------------------------------------------------------------
    def load_model(self):
        """Serve the current manifest; fall back to the previous one if the artifact is missing or corrupt."""
        for name in ("model_manifest.json", "model_manifest.prev.json"):
            p = self.dir / name
            if not p.exists():
                continue
            try:
                m = json.loads(p.read_text(encoding="utf-8"))
                path = Path(m["model_path"])
                path = path if path.exists() else self.models_dir / path.name
                if sha256_file(path) != m["model_sha256"]:
                    raise ValueError("model_sha256 mismatch")
                model = joblib.load(path)
            except Exception as e:  # noqa: BLE001
                self.emit(None, "ERROR", "MODEL_LOAD_FAILED", {"manifest": name, "error": f"{type(e).__name__}: {e}"})
                continue
            with self.lock:
                self.model, self.manifest = model, m
            if name != "model_manifest.json":
                self.emit(None, "ERROR", "FELL_BACK_TO_PREVIOUS_MODEL", {"model_version": m["model_version"]})
            self.status["model_version"] = m["model_version"]
            M.MODEL_INFO.clear()
            M.MODEL_INFO.labels(version=m["model_version"]).set(1)
            return True
        with self.lock:
            self.model = self.manifest = None
        return False

    def ensure_model(self):
        if self.model is None and len(build_dataset(self.history)[1].dropna()) >= P.MIN_TRAIN_ROWS:
            try:
                r, m = train_and_register(self.history, self.models_dir, self.dir)
                self.load_model()
                self.emit(None, "TRAIN", "COMPLETED", {"reason": "no serving model", "model_version": m["model_version"],
                                                       "data_sha256": m["data_sha256"], "mlflow_run_id": m["mlflow_run_id"]})
                self.emit(None, "PROMOTE", "PROMOTED", {"new_version": m["model_version"], "new_sha256": m["model_sha256"],
                                                        "old_version": None, "serving": True})
            except Exception as e:  # noqa: BLE001
                self.emit(None, "ERROR", "INITIAL_TRAIN_FAILED", {"error": f"{type(e).__name__}: {e}"})

    # ---- labels / ledger --------------------------------------------------------------------------
    def _settle(self):
        dates = [b["date"] for b in self.history]
        for e in self.state["ledger"]:
            if e["label"] is not None:
                continue
            i = bisect_left(dates, e["as_of"])
            if i + 1 < len(dates) and dates[i] == e["as_of"]:
                e["label"] = int(self.history[i + 1]["close"] > self.history[i]["close"])
                e["brier"] = drift.brier(e["probability_up"], e["label"])

    def final_metrics(self):
        done = [e for e in self.state["ledger"] if e["label"] is not None]
        y, p = np.array([e["label"] for e in done]), np.array([e["probability_up"] for e in done])
        n = self.counters["predicted"] + self.counters["abstained"]
        return {"matured": len(done), "brier": float(np.mean((p - y) ** 2)) if len(done) else None,
                "accuracy": float(accuracy_score(y, p > 0.5)) if len(done) else None,
                "balanced_accuracy": float(balanced_accuracy_score(y, p > 0.5)) if len(set(y)) == 2 else None,
                "coverage": self.counters["predicted"] / n if n else None, **self.counters}

    # ---- drift + adaptation -----------------------------------------------------------------------
    def _drift_check(self, event_id):
        if not self.manifest:
            self.emit(event_id, "DRIFT_CHECK", "SKIPPED_NO_MODEL", {"result": "no serving model"})
            return {"detected": False}, {"detected": False}
        T = self.manifest["trained_through"]
        ref = drift.drift_frame([b for b in self.history if b["date"] <= T]).iloc[-P.DRIFT_REF_ROWS:]
        d = drift.data_drift(ref, drift.drift_frame(self.history))
        mv = self.manifest["model_version"]
        pf = drift.perf_drift([e["brier"] for e in self.state["ledger"] if e["brier"] is not None and e["model_version"] == mv])
        detected = d["detected"] or pf["detected"]
        outcome = "DETECTED" if detected else ("INSUFFICIENT" if d["status"] == "INSUFFICIENT" else "CLEAR")
        ev = self.emit(event_id, "DRIFT_CHECK", outcome, {
            "statistic": d["statistic"], "threshold": d["threshold"], "window": d["window"], "reference_through": T,
            "data": d, "performance": pf, "detected": detected})
        self.state["drift_detected"] = detected
        self.status["drift_detected"] = detected
        M.DRIFT.set(int(detected))
        if d["statistic"] is not None:
            M.DRIFT_STATISTIC.set(d["statistic"])
        if pf["statistic"] is not None:
            M.PERF_BRIER.set(pf["statistic"])
        st = self.state
        if detected and not st["pending_retrain"] and not (self.thread and self.thread.is_alive()) \
                and len(self.history) - st["last_attempt_bars"] >= P.RETRAIN_COOLDOWN_BARS:
            r = self.emit(event_id, "RETRAIN_REQUESTED", "REQUESTED", {
                "trigger_evidence_id": ev["evidence_id"], "drifted_features": d["drifted_features"],
                "performance_drift": pf["detected"]})
            st["pending_retrain"] = {"trigger_event": event_id, "trigger_evidence_id": ev["evidence_id"],
                                     "request_evidence_id": r["evidence_id"], "blocked": False}
        if st["pending_retrain"]:
            self._try_launch()
        return d, pf

    def _sufficiency(self):
        _, y = build_dataset(self.history)
        labeled = int(y.notna().sum())
        T = self.manifest["trained_through"] if self.manifest else None
        new = labeled if T is None else sum(b["date"] >= T for b in self.history) - 1
        return labeled >= P.MIN_TRAIN_ROWS and new >= P.MIN_NEW_LABELS, {
            "labeled_rows": labeled, "required_rows": P.MIN_TRAIN_ROWS, "new_labels": new, "required_new": P.MIN_NEW_LABELS}

    def _try_launch(self):
        p = self.state["pending_retrain"]
        if self.thread and self.thread.is_alive():
            return
        ok, info = self._sufficiency()
        if not ok:
            if not p["blocked"]:
                p["blocked"] = True
                self.emit(p["trigger_event"], "RETRAIN_REQUESTED", "BLOCKED_INSUFFICIENT_DATA",
                          {"trigger_evidence_id": p["trigger_evidence_id"], **info, "will_resume": True})
            return
        hist = [dict(b) for b in self.history]
        self.thread = threading.Thread(target=self._retrain_worker, args=(hist, dict(p), p["blocked"]), daemon=True)
        self.thread.start()

    def wait_retrain(self, timeout=300):
        if self.thread:
            self.thread.join(timeout)

    def _gate(self, r, champ):
        n = len(r["y_holdout"])
        cand, base = r["holdout_model"]["brier"], r["holdout_baseline"]["brier"]
        champ_b = None if champ is None else float(
            np.mean((champ.predict_proba(r["X_holdout"])[:, 1] - r["y_holdout"].to_numpy()) ** 2))
        crit = {"min_window": P.GATE_MIN_WINDOW, "margin": P.GATE_MARGIN, "must_not_exceed_baseline": True}
        why = []
        if n < P.GATE_MIN_WINDOW:
            why.append("window too small")
        if champ_b is not None and not cand <= champ_b - P.GATE_MARGIN:
            why.append("does not beat incumbent by margin")
        if not cand <= base:
            why.append("worse than baseline")
        return {"passed": not why, "reasons": why, "window": n, "candidate_brier": float(cand),
                "incumbent_brier": champ_b, "baseline_brier": float(base), "criteria": crit}

    def _retrain_worker(self, hist, p, resumed):
        ev, trig = p["trigger_event"], p["trigger_evidence_id"]
        champ_m, champ = self.manifest, self.model
        try:
            data_sha = canonical_sha256(hist)
            self.emit(ev, "TRAIN", "STARTED", {"trigger_evidence_id": trig, "data_sha256": data_sha, "rows": len(hist),
                                               "label_cutoff": hist[-1]["date"], "resumed_after_block": resumed})
            r = fit_and_evaluate(hist, holdout_n=P.GATE_WINDOW)
            m = log_candidate(hist, r, self.models_dir, tags={"trigger_evidence_id": trig})
            self.emit(ev, "TRAIN", "COMPLETED", {"candidate_version": m["model_version"], "candidate_sha256": m["model_sha256"],
                                                 "trained_through": m["trained_through"], "mlflow_run_id": m["mlflow_run_id"],
                                                 "family": m["model_family"], "holdout": r["holdout_model"]})
            g = self._gate(r, champ)
            self.emit(ev, "QUALITY_CHECK", "PASSED" if g["passed"] else "FAILED",
                      {**g, "candidate_version": m["model_version"],
                       "incumbent_version": champ_m["model_version"] if champ_m else None})
            if g["passed"]:
                self._promote(ev, m, champ_m, g, trig)
            else:
                tag_run(m["mlflow_run_id"], decision="rejected")
                self.emit(ev, "REJECT", "REJECTED", {"candidate_version": m["model_version"], "reasons": g["reasons"],
                                                     "serving_version": champ_m["model_version"] if champ_m else None,
                                                     "fallback_preserved": True})
                self._bump("rejected")
        except Exception as e:  # noqa: BLE001
            self._bump("failed")
            self.emit(ev, "ERROR", "RETRAIN_FAILED", {"trigger_evidence_id": trig, "error": f"{type(e).__name__}: {e}"})
        finally:
            with self.lock:
                self.state["pending_retrain"] = None
                self.state["last_attempt_bars"] = len(hist)
                self._save()

    def _promote(self, ev, m, old, gate, trig):
        cur, prev = self.dir / "model_manifest.json", self.dir / "model_manifest.prev.json"
        if cur.exists():
            shutil.copyfile(cur, prev)  # fallback
        write_manifest({**m, "promotion": {"previous_version": old["model_version"] if old else None,
                                           "previous_sha256": old["model_sha256"] if old else None,
                                           "trigger_evidence_id": trig, "gate": gate, "promoted_at": iso(self.now())}}, self.dir)
        tag_run(m["mlflow_run_id"], decision="promoted")
        self.load_model()  # hot reload from disk, hash-verified
        serving = self.manifest["model_version"] if self.manifest else None
        self._bump("promoted")
        self.emit(ev, "PROMOTE", "PROMOTED" if serving == m["model_version"] else "PROMOTE_NOT_SERVING", {
            "old_version": old["model_version"] if old else None, "old_sha256": old["model_sha256"] if old else None,
            "new_version": m["model_version"], "new_sha256": m["model_sha256"], "serving_model_version": serving,
            "trigger_evidence_id": trig})

    # ---- one event --------------------------------------------------------------------------------
    def _payload(self, event_id, as_of, target, status, reason, p=None, data_sha=None, drift_flag=False):
        m = self.manifest
        if status == "PREDICTED" and not (m and m["trained_through"] <= as_of):
            return None
        return {"schema_version": "1.0", "roll_no": self.roll_no, "session_id": self.client.session_id if self.client else None,
                "event_id": event_id, "symbol": "NVDA", "as_of": as_of, "target_date": target, "status": status,
                "direction": direction(p) if status == "PREDICTED" else None,
                "probability_up": p if status == "PREDICTED" else None,
                "model_version": m["model_version"] if m else None, "model_sha256": m["model_sha256"] if m else None,
                "trained_through": m["trained_through"] if m else None, "data_sha256": data_sha,
                "drift_detected": bool(drift_flag), "reason_code": reason}

    def process_snapshot(self, event_id, as_of, target_date, deadline_utc, snapshot):
        """FETCH is done by the caller. Validates, checks drift, decides, submits (replay) and records."""
        t0 = time.monotonic()
        errs = validate_bars(snapshot)
        if snapshot and snapshot[-1].get("date") != as_of:
            errs.append({"code": "AS_OF_MISMATCH", "message": f"last bar {snapshot[-1].get('date')} != as_of {as_of}"})
        try:
            data_sha = canonical_sha256(snapshot)
        except (TypeError, ValueError, KeyError):
            data_sha = None
        self.emit(event_id, "VALIDATE", "FAILED" if errs else "OK", {"n_bars": len(snapshot), "n_errors": len(errs),
                                                                     "errors": errs[:20], "data_sha256": data_sha})
        reason, p = None, None
        if errs:
            self._bump("validation_failures")
            self.emit(event_id, "DRIFT_CHECK", "SKIPPED_INVALID_DATA", {"result": "not evaluated: malformed data is a "
                                                                        "validation failure, not drift"})
            reason = "INVALID_DATA"
        else:
            self.history = reconcile(self.history, snapshot)
            self._settle()
            d, pf = self._drift_check(event_id)
            if self.model is None or self.manifest is None:
                reason = "MODEL_UNAVAILABLE"
            elif len(self.history) < P.MIN_BARS_PREDICT:
                reason = "INSUFFICIENT_DATA"
            elif d["detected"] and pf["detected"]:
                reason = "DRIFT_UNSAFE"  # inputs shifted AND matured predictions are bad: stand down until a retrain lands
            else:
                X, _ = build_dataset(self.history)
                if len(X) == 0 or X.index[-1] != as_of:
                    reason = "INSUFFICIENT_DATA"
                else:
                    p = float(self.model.predict_proba(X.iloc[[-1]])[0, 1])
                    if not 0 <= p <= 1:
                        reason, p = "MODEL_UNAVAILABLE", None
        flag = bool(self.state["drift_detected"])
        payload = self._payload(event_id, as_of, target_date, "PREDICTED" if reason is None else "ABSTAINED",
                                reason or "OK", p, data_sha, flag)
        if payload is None:  # model trained past as_of: unusable for this event
            payload = self._payload(event_id, as_of, target_date, "ABSTAINED", "MODEL_UNAVAILABLE", None, data_sha, flag)
        if payload["status"] == "PREDICTED":
            self.emit(event_id, "PREDICT", "OK", {"probability_up": p, "direction": payload["direction"],
                                                 "latency_s": time.monotonic() - t0})
        else:
            self.emit(event_id, "ABSTAIN", payload["reason_code"], {"reason_code": payload["reason_code"]})
        self._submit(payload, deadline_utc)
        M.LATENCY.observe(time.monotonic() - t0)
        M.EVENTS.inc()
        M.LAST_EVENT_TS.set(time.time())
        self.status.update(last_event_id=event_id, state="IDLE")
        self._save()
        return payload

    def _submit(self, payload, deadline_utc):
        eid, st = payload["event_id"], self.state
        st["last_payload"] = payload
        if self.client is None:
            self.emit(eid, "SUBMIT", "SKIPPED_OFFLINE", {"status": payload["status"]})
            res = {"status": "ACCEPTED", "http_status": None, "receipt": None}
        else:
            st["inflight"] = sorted(set(st["inflight"]) | {eid})
            self._save()
            res = self.client.submit_prediction(payload, deadline_utc)
            rc = res["receipt"] or {}
            self.emit(eid, "SUBMIT", res["status"], {"http_status": res["http_status"], "receipt_id": rc.get("receipt_id"),
                                                    "payload_status": payload["status"]})
        if res["status"] in FINAL:
            st["inflight"] = [e for e in st["inflight"] if e != eid]
            st["handled"][eid] = res["status"]
        if res["status"] == "ACCEPTED":
            self.notifier.send("prediction", payload)
            self._bump("predicted" if payload["status"] == "PREDICTED" else "abstained")
            self.status["last_receipt_id"] = (res["receipt"] or {}).get("receipt_id", self.status["last_receipt_id"])
            if payload["status"] == "PREDICTED":
                st["ledger"].append({"as_of": payload["as_of"], "target_date": payload["target_date"],
                                     "probability_up": payload["probability_up"], "model_version": payload["model_version"],
                                     "label": None, "brier": None})
        else:
            self._bump("submission_failures")

    # ---- phases -----------------------------------------------------------------------------------
    def _fetch(self, session):
        bars, path = self.client.get_bars(session)
        self.emit(session.get("event_id"), "FETCH", "OK", {"n_bars": len(bars), "snapshot": str(path)})
        return bars

    def _waiting(self, session):
        if self.status["state"] != "WAITING":
            try:
                bars = self._fetch(session)
                errs = validate_bars(bars)
                self.emit(None, "VALIDATE", "FAILED" if errs else "OK", {"n_errors": len(errs), "errors": errs[:20]})
                if not errs:
                    self.history = reconcile(self.history, bars)
            except (EventChanged, ApiError) as e:
                self.emit(None, "ERROR", "WARMUP_FETCH_FAILED", {"error": str(e)})
            self.ensure_model()
            self._save()
        self.status["state"] = "WAITING"

    def _open(self, session):
        eid = session["event_id"]
        if eid in self.state["handled"]:
            return
        self.status["state"] = "PROCESSING"
        try:
            bars = self._fetch(session)
        except EventChanged:
            return  # event moved between requests: discard and re-poll
        self.process_snapshot(eid, session["as_of"], session["next_session"], session["deadline_utc"], bars)

    def _closed(self, session):
        """No new decisions; recover receipts for payloads persisted but never acknowledged."""
        for eid in list(self.state["inflight"]):
            rec = self.client.stored(eid)
            if rec and not rec["receipt"]:
                res = self.client.submit_prediction(rec["payload"], iso(self.now()))
                self.emit(eid, "SUBMIT", f"RECOVERY_{res['status']}", {"http_status": res["http_status"]})
                if res["status"] in FINAL:
                    self.state["inflight"] = [e for e in self.state["inflight"] if e != eid]
                    self.state["handled"][eid] = res["status"]
                    self._save()
        self.status["state"] = "CLOSED"

    def _finished(self, session):
        try:
            bars = self._fetch(session)
            if not validate_bars(bars):
                self.history = reconcile(self.history, bars)
        except (EventChanged, ApiError) as e:
            self.emit(None, "ERROR", "FINAL_FETCH_FAILED", {"error": str(e)})
        self._settle()
        m = self.final_metrics()
        _write_json(self.dir / "final_metrics.json", m)
        self.emit(None, "VALIDATE", "FINISHED", {"final_metrics": m})
        self.wait_retrain()
        self.state["finished"] = True
        self._save()
        self.status["state"] = "FINISHED"
        self.emitter.drain(max_wait=self.final_flush_seconds())

    def final_flush_seconds(self):
        u = self.emitter.until
        return max(1, (parse_utc(u) - self.now()).total_seconds()) if u else 60

    def step(self):
        """One poll iteration. Returns the phase handled (or an error tag)."""
        try:
            s = self.client.get_session()
        except AuthError as e:
            self.emit(None, "ERROR", "AUTH_ERROR", {"error": str(e)})
            return "AUTH_ERROR"
        except ApiError as e:
            self.extra_wait = e.retry_after or 0
            self.emit(None, "ERROR", "SESSION_POLL_FAILED", {"error": str(e), "retry_after": e.retry_after})
            return "ERROR"
        self.poll = s.get("poll_seconds") or self.poll
        if s.get("evidence_deadline_utc"):
            self.emitter.until = s["evidence_deadline_utc"]
        phase = s["phase"]
        try:
            {"WAITING": self._waiting, "OPEN": self._open, "CLOSED": self._closed, "FINISHED": self._finished}[phase](s)
        except Exception as e:  # noqa: BLE001 - keep listening whatever happens
            self.extra_wait = getattr(e, "retry_after", None) or 0
            self.emit(s.get("event_id"), "ERROR", "STEP_FAILED", {"phase": phase, "error": f"{type(e).__name__}: {e}"})
            return "ERROR"
        return phase

    def run(self):
        if self.mode == "offline":
            self.ensure_model()
            self.status["state"] = "OFFLINE_READY"
            self.stop.wait()
            return
        while not self.stop.is_set() and not self.state["finished"]:
            self.step()
            if not self.state["finished"]:
                self.sleep(max(self.poll, min(self.extra_wait, 30)))  # honour Retry-After, but keep polling soon
                self.extra_wait = 0
