"""End-to-end replay simulation against the local mock instructor API, using the real Docker stack.

  python scripts/demo_replay.py

What it does: starts the mock on :9000, recreates the `app` container with DATA_MODE=replay pointed at it, plays
WAITING -> OPEN evt-1 (malformed bar, fires the data-quality alert) -> OPEN evt-2, evt-3 (clean) -> FINISHED, then
cross-checks the container's predictions.jsonl / agent_events.jsonl / agent_receipts.jsonl against what the mock actually
received, exports them to evidence/replay_demo/, records the Prometheus/Alertmanager alert state, and finally puts the
stack back in offline mode. Exit code 0 only if every check passes."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import APP, AM, PROM, ROOT, env_value, get, redact, slack_counters  # noqa: E402
from src.data.prep import load_bars  # noqa: E402
from tests.mock_server import MockMarket, corrupt  # noqa: E402

GAP = int(os.environ.get("DEMO_GAP", "45"))
SESSION = os.environ.get("DEMO_SESSION", f"demo-{int(time.time())}")
ROLL = env_value("ROLL_NO")
REPLAY_ENV = {"DATA_MODE": "replay", "MARKET_API_URL": "http://host.docker.internal:9000",
              "MARKET_API_TOKEN": "demo-token", "SESSION_ID": SESSION}


def compose(*args, env=None, check=True):
    return subprocess.run(["docker", "compose", *args], cwd=ROOT, env={**os.environ, **(env or {})},
                          capture_output=True, text=True, check=check)


def wait_for(fn, what, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        try:
            v = fn()
            if v:
                return v
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    sys.exit(f"timed out waiting for {what}")


def continuation(bars, n, seed=7):
    r = np.random.default_rng(seed)
    close, rets = bars[-1]["close"], np.diff(np.log([b["close"] for b in bars]))
    vols = [b["volume"] for b in bars]
    dates = pd.bdate_range(pd.Timestamp(bars[-1]["date"]) + pd.Timedelta(days=1), periods=n).strftime("%Y-%m-%d")
    out = []
    for d in dates:
        close *= float(np.exp(r.choice(rets)))
        out.append({"date": d, "open": close, "high": close * 1.01, "low": close * 0.99, "close": close,
                    "volume": int(r.choice(vols))})
    return out


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def main():
    dev = load_bars("data/nvda.csv")
    ext = dev + continuation(dev, 4)
    n = len(dev)
    m = MockMarket(roll_no=ROLL, token="demo-token", session_id=SESSION, host="0.0.0.0", port=9000).start()
    m.set_waiting(dev)
    slack_before = slack_counters()
    print(f"session {SESSION}; mock instructor API on :9000; recreating app in replay mode")
    compose("up", "-d", env=REPLAY_ENV)
    wait_for(lambda: json.loads(get(APP + "/ready")).get("ready"), "app /ready")
    wait_for(lambda: ("GET", "/v1/bars") in m.calls, "warm-up fetch")
    plan = [("evt-0001", corrupt(ext[:n + 1], "neg_volume")), ("evt-0002", ext[:n + 2]), ("evt-0003", ext[:n + 3])]
    for i, (eid, bars) in enumerate(plan, 1):
        m.set_open(eid, bars, ext[n + i]["date"], deadline_in=GAP)
        wait_for(lambda: eid in m.preds, f"prediction for {eid}")
        p, rc = m.preds[eid]
        print(f"  {eid}: {p['status']:9} {p['reason_code']:13} p_up={p['probability_up']} receipt={rc['receipt_id'][:8]}")
        if i == 1:  # capture the alert now: its 5m window must not expire before the final checks
            def firing():
                a = json.loads(get(PROM + "/api/v1/alerts"))["data"]["alerts"]
                b = json.loads(get(AM + "/api/v2/alerts"))
                ok = any(x["labels"]["alertname"] == "NvdaDataQualityFailure" and x["state"] == "firing" for x in a) and                     any(x["labels"]["alertname"] == "NvdaDataQualityFailure" for x in b)
                return (a, b) if ok else None
            alerts, am = wait_for(firing, "NvdaDataQualityFailure firing in Prometheus and Alertmanager", 120) or ([], [])
        time.sleep(GAP)
        m.set_closed()
    m.set_finished()
    m.bars, m.as_of = ext[:n + 4], ext[n + 3]["date"]
    wait_for(lambda: json.loads(get(APP + "/agent/status"))["state"] == "FINISHED", "FINISHED handled")
    status = json.loads(get(APP + "/agent/status"))
    latest = json.loads(get(APP + "/prediction/latest"))

    tmp = Path(tempfile.mkdtemp())

    def pull():
        shutil.rmtree(tmp, ignore_errors=True)
        compose("cp", "app:/evidence/.", str(tmp))
        ev = [e for e in jl(tmp / "agent_events.jsonl") if e["session_id"] == SESSION]
        rc = [r for r in jl(tmp / "agent_receipts.jsonl") if r["payload"]["session_id"] == SESSION]
        return ev, rc

    ev, rc = pull()
    for _ in range(40):  # evidence uploads are asynchronous: wait for the queue to drain
        if {e["evidence_id"] for e in ev} <= {r["payload"]["evidence_id"] for r in rc if r["http_status"] in (200, 201)}:
            break
        time.sleep(3)
        ev, rc = pull()
    preds = [p for p in jl(tmp / "predictions.jsonl") if p["session_id"] == SESSION]
    fm = json.loads((tmp / "final_metrics.json").read_text())

    checks = []

    def check(name, ok):
        checks.append(bool(ok))
        print(("PASS  " if ok else "FAIL  ") + name)

    pkeys = {"timestamp_utc", "roll_no", "session_id", "event_id", "attempt_no", "payload", "http_status", "receipt", "error"}
    check("server accepted exactly 3 predictions (one per event)", len(m.preds) == 3)
    for eid, (payload, receipt) in m.preds.items():
        mine = [p for p in preds if p["event_id"] == eid]
        check(f"predictions.jsonl {eid}: accepted attempt equals the server's copy and receipt",
              any(p["payload"] == payload and p["receipt"] == receipt and p["http_status"] in (200, 201) for p in mine))
        check(f"predictions.jsonl {eid}: required fields present, roll_no={ROLL!r} string",
              all(set(p) == pkeys and p["roll_no"] == ROLL for p in mine))
    check("evt-0001 ABSTAINED/INVALID_DATA with null direction and probability",
          (lambda p: p["status"] == "ABSTAINED" and p["reason_code"] == "INVALID_DATA" and p["direction"] is None
           and p["probability_up"] is None)(m.preds["evt-0001"][0]))
    check("evt-0002 and evt-0003 PREDICTED with probability in [0,1] and direction rule",
          all(m.preds[e][0]["status"] == "PREDICTED" and 0 <= m.preds[e][0]["probability_up"] <= 1 and
              m.preds[e][0]["direction"] == ("UP" if m.preds[e][0]["probability_up"] > 0.5 else "DOWN")
              for e in ("evt-0002", "evt-0003")))
    sent = {r["payload"]["evidence_id"]: r for r in rc if r["http_status"] in (200, 201)}
    check(f"agent_receipts.jsonl: all {len(ev)} local trace events delivered with a receipt",
          {e["evidence_id"] for e in ev} <= set(sent))
    check("agent_receipts.jsonl: payload and receipt equal what the server stored",
          all(m.evidence[i][0] == r["payload"] and m.evidence[i][1] == r["receipt"] for i, r in sent.items() if i in m.evidence))
    check("server received as many evidence records as the local trace", len(m.evidence) == len(ev))
    check("agent_receipts.jsonl: fields exactly {timestamp_utc,payload,http_status,receipt,error}",
          all(set(r) == {"timestamp_utc", "payload", "http_status", "receipt", "error"} for r in rc))

    def acts(eid):
        return {e["action"] + ":" + e["outcome"] for e in ev if e["event_id"] == eid}

    check("evt-0001 trace: FETCH, VALIDATE FAILED, DRIFT_CHECK skipped, ABSTAIN, SUBMIT ACCEPTED",
          {"FETCH:OK", "VALIDATE:FAILED", "DRIFT_CHECK:SKIPPED_INVALID_DATA", "ABSTAIN:INVALID_DATA", "SUBMIT:ACCEPTED"} <= acts("evt-0001"))
    for e in ("evt-0002", "evt-0003"):
        a = acts(e)
        check(f"{e} trace: FETCH, VALIDATE OK, DRIFT_CHECK, PREDICT, SUBMIT ACCEPTED",
              {"FETCH:OK", "VALIDATE:OK", "PREDICT:OK", "SUBMIT:ACCEPTED"} <= a and any(x.startswith("DRIFT_CHECK:") for x in a))
    check("agent_events.jsonl: required fields on every line",
          all({"timestamp_utc", "roll_no", "session_id", "event_id", "action", "outcome", "model_version", "details"} <= set(e) for e in ev))
    check("final metrics: 2 predicted, 1 abstained, 2 labels matured",
          fm["predicted"] == 2 and fm["abstained"] == 1 and fm["matured"] == 2)
    check("latest prediction endpoint equals the last event's envelope", latest == m.preds["evt-0003"][0])
    blob = "".join(p.read_text(encoding="utf-8", errors="ignore") for p in tmp.rglob("*") if p.is_file())
    check("no bearer token or Slack webhook in any evidence file", "demo-token" not in blob and
          not (env_value("SLACK_WEBHOOK_URL") and env_value("SLACK_WEBHOOK_URL") in blob))

    # alert evidence: Prometheus fired the data-quality rule, Alertmanager routed it to Slack
    try:
        wait_for(lambda: slack_counters()["sent"] > slack_before["sent"], "Slack notification", 150)
    except SystemExit:
        pass
    slack_after = slack_counters()
    fired = [a for a in alerts if a["labels"]["alertname"] == "NvdaDataQualityFailure" and a["state"] == "firing"]
    check("Prometheus rule NvdaDataQualityFailure fired from the malformed event", bool(fired))
    check("Alertmanager received it and routed it to the slack receiver",
          any(a["labels"]["alertname"] == "NvdaDataQualityFailure" and "slack" in [r["name"] for r in a["receivers"]] for a in am))
    check("Alertmanager Slack notifications sent (no failures)",
          slack_after["sent"] > slack_before["sent"] and slack_after["failed"] == slack_before["failed"])

    out = ROOT / "evidence" / "replay_demo"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name, rows in (("predictions.jsonl", preds), ("agent_events.jsonl", ev), ("agent_receipts.jsonl", rc)):
        (out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    shutil.copy(tmp / "final_metrics.json", out / "final_metrics.json")
    shutil.copytree(tmp / "snapshots", out / "snapshots", ignore=lambda d, f: [x for x in f if "warmup" in x])
    summary = {"session_id": SESSION, "checks_passed": sum(checks), "checks_total": len(checks), "agent_status": status,
               "predictions": {k: {"status": v[0]["status"], "reason_code": v[0]["reason_code"],
                                   "probability_up": v[0]["probability_up"], "receipt_id": v[1]["receipt_id"]}
                               for k, v in m.preds.items()},
               "prometheus_alerts": [{"alertname": a["labels"]["alertname"], "state": a["state"], "activeAt": a["activeAt"]}
                                     for a in alerts],
               "alertmanager_alerts": [{"alertname": a["labels"]["alertname"], "receivers": [r["name"] for r in a["receivers"]],
                                        "startsAt": a["startsAt"]} for a in am],
               "slack_notifications": {"before": slack_before, "after": slack_after}}
    (out / "summary.json").write_text(redact(json.dumps(summary, indent=2)), encoding="utf-8")

    print("restoring offline mode")
    m.stop()
    compose("up", "-d")
    wait_for(lambda: json.loads(get(APP + "/ready")).get("ready"), "app /ready after restore")
    ok = all(checks)
    print(f"\n{sum(checks)}/{len(checks)} checks passed; evidence exported to evidence/replay_demo/")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
