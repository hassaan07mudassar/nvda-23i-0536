import json
import queue
import threading
import time

from src.client.market_api import make_evidence, parse_utc, utc_now

TERMINAL = {"ACCEPTED", "AUTH_ERROR", "CONFLICT", "CONTRACT_ERROR", "REJECTED"}


class Emitter:
    """Every agent step is appended to agent_events.jsonl synchronously (cheap) and, in replay mode, queued for
    central delivery by a background thread, so evidence uploads can never delay a prediction."""

    def __init__(self, evidence_dir, roll_no, session_id, client=None, now=utc_now, retry_delay=1.0, give_up_after=1800):
        self.dir, self.roll_no, self.session_id, self.client, self.now = evidence_dir, roll_no, session_id, client, now
        self.retry_delay, self.give_up_after = retry_delay, give_up_after  # give_up_after: seconds, used only while no cutoff is known
        self.until = None  # evidence cutoff (RFC3339) once the server advertises it
        self.q, self.lock, self.failing = queue.Queue(), threading.Lock(), {}  # failing: evidence_id -> (first failure time, rounds)
        self.sent = self.dropped = 0
        if client:
            self.recover()
            threading.Thread(target=self._loop, daemon=True).start()

    def emit(self, event_id, action, outcome, model_version=None, details=None, evidence_id=None):
        e = make_evidence(self.roll_no, self.session_id, event_id, action, outcome, model_version, details,
                          evidence_id, self.now)
        with self.lock, open(self.dir / "agent_events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(e, ensure_ascii=False, allow_nan=False) + "\n")
        if self.client:
            self.q.put(e)
        return e

    def recover(self):
        """Re-queue envelopes persisted before a restart that never got a receipt."""
        for p in sorted((self.client.dir / "evidence_pending").glob("*.json")):
            rec = json.loads(p.read_text(encoding="utf-8"))
            if not rec["receipt"] and not rec["final"]:
                self.q.put(rec["payload"])

    def _loop(self):
        while True:
            e = self.q.get()
            try:
                r = self.client.send_evidence(e, None, 3)
                if r["status"] in TERMINAL:
                    self.sent += r["status"] == "ACCEPTED"
                else:
                    t0, n = self.failing.get(e["evidence_id"], (time.monotonic(), 0))
                    self.failing[e["evidence_id"]] = (t0, n + 1)
                    # keep retrying until the server's evidence cutoff; with no cutoff known, for give_up_after seconds
                    past = self.now() > parse_utc(self.until) if self.until else time.monotonic() - t0 > self.give_up_after
                    if past:
                        self.dropped += 1
                    else:
                        time.sleep(min(self.retry_delay * (n + 1), 5))
                        self.q.put(e)
            except Exception:  # noqa: BLE001 - uploader must survive anything
                self.dropped += 1
            finally:
                self.q.task_done()

    def drain(self, max_wait=60):
        """Block until every queued envelope has a final disposition (or max_wait elapses). True if drained."""
        end = time.monotonic() + max_wait
        while self.q.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)
        return not self.q.unfinished_tasks
