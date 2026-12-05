"""Send a real alert through the running Alertmanager and prove Slack accepted it.
Run with the stack up:  python scripts/slack_alert_proof.py
Evidence (webhook redacted) -> evidence/slack_alert_evidence.md
Proof = Alertmanager's own `alertmanager_notifications_total{integration="slack"}` rises while `..._failed_total` does not:
Alertmanager counts a notification as sent only after Slack's webhook answered 2xx. It cannot see the channel itself,
so confirm the message visually too."""
import sys
import time
from datetime import datetime, timedelta, timezone

from common import AM, ROOT, get, post, redact, slack_counters


def main():
    if get(AM + "/-/ready").strip() != "OK":
        sys.exit("Alertmanager is not ready; run `docker compose up -d` first")
    before = slack_counters()
    now = datetime.now(timezone.utc)
    alert = {"labels": {"alertname": "NvdaSlackDeliveryProof", "severity": "info", "source": "scripts/slack_alert_proof.py"},
             "annotations": {"summary": "Alertmanager to Slack delivery proof (test alert)",
                             "description": "Sent by scripts/slack_alert_proof.py to verify routing. No action needed."},
             "startsAt": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
             "endsAt": (now + timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ")}
    status, _ = post(AM + "/api/v2/alerts", [alert])
    print("posted alert to Alertmanager, HTTP", status)
    after = before
    for _ in range(30):
        time.sleep(2)
        after = slack_counters()
        if after["sent"] > before["sent"] or after["failed"] > before["failed"]:
            break
    ok = after["sent"] > before["sent"] and after["failed"] == before["failed"]
    import json

    seen = [{"alertname": x["labels"]["alertname"], "state": x["status"]["state"],
             "receivers": [r["name"] for r in x["receivers"]], "startsAt": x["startsAt"]}
            for x in json.loads(get(AM + "/api/v2/alerts")) if x["labels"]["alertname"] == "NvdaSlackDeliveryProof"]
    md = f"""# Alertmanager to Slack delivery evidence

- Generated (UTC): {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")}
- Method: `python scripts/slack_alert_proof.py` posted alert `NvdaSlackDeliveryProof` to Alertmanager
  (`POST /api/v2/alerts`, HTTP {status}). Alertmanager routed it to the `slack` receiver, which reads the webhook from the
  runtime environment (`SLACK_WEBHOOK_URL` in `.env`, written to a file inside the container). **The webhook URL is not
  recorded here.**
- Verdict: **{"DELIVERED (Slack accepted the notification)" if ok else "NOT CONFIRMED"}**

| Alertmanager counter (integration=slack) | before | after |
|---|---:|---:|
| `alertmanager_notifications_total` (successful) | {before["sent"]:.0f} | {after["sent"]:.0f} |
| `alertmanager_notifications_failed_total` | {before["failed"]:.0f} | {after["failed"]:.0f} |

Alertmanager increments the success counter only after the Slack webhook returned a 2xx response.

## The alert as Alertmanager holds it (`GET /api/v2/alerts`)
```json
{json.dumps(seen, indent=2)}
```
"""
    (ROOT / "evidence").mkdir(exist_ok=True)
    (ROOT / "evidence" / "slack_alert_evidence.md").write_text(redact(md), encoding="utf-8")
    print(f"slack sent {before['sent']:.0f}->{after['sent']:.0f}, failed {before['failed']:.0f}->{after['failed']:.0f}:",
          "DELIVERED" if ok else "NOT CONFIRMED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
