# Alertmanager to Slack delivery evidence

- Generated (UTC): 2026-12-05 07:39:18
- Method: `python scripts/slack_alert_proof.py` posted alert `NvdaSlackDeliveryProof` to Alertmanager
  (`POST /api/v2/alerts`, HTTP 200). Alertmanager routed it to the `slack` receiver, which reads the webhook from the
  runtime environment (`SLACK_WEBHOOK_URL` in `.env`, written to a file inside the container). **The webhook URL is not
  recorded here.**
- Verdict: **DELIVERED (Slack accepted the notification)**

| Alertmanager counter (integration=slack) | before | after |
|---|---:|---:|
| `alertmanager_notifications_total` (successful) | 3 | 4 |
| `alertmanager_notifications_failed_total` | 0 | 0 |

Alertmanager increments the success counter only after the Slack webhook returned a 2xx response.

## The alert as Alertmanager holds it (`GET /api/v2/alerts`)
```json
[
  {
    "alertname": "NvdaSlackDeliveryProof",
    "state": "active",
    "receivers": [
      "slack"
    ],
    "startsAt": "2026-12-05T07:39:12.000Z"
  }
]
```
