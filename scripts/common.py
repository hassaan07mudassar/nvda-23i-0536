import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROM, AM, APP, GRAFANA = "http://127.0.0.1:19090", "http://127.0.0.1:19093", "http://127.0.0.1:8000", "http://127.0.0.1:13000"


def env_value(key):
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.startswith(key + "="):
            return line.split("=", 1)[1].strip()
    return ""


def redact(text):
    """Remove the Slack webhook (full URL, its path, and its secret token) from any text before it is saved."""
    hook = env_value("SLACK_WEBHOOK_URL")
    for secret in filter(None, [hook, hook.rsplit("/", 1)[-1] if hook else ""]):
        text = text.replace(secret, "<REDACTED>")
    return re.sub(r"hooks\.slack\.com/services/\S+", "hooks.slack.com/services/<REDACTED>", text)


def get(url, timeout=8):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode()


def post(url, obj, timeout=8):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, r.read().decode()


def slack_counters():
    """Alertmanager's own counters for the Slack integration (successful / failed notifications)."""
    out = {}
    for line in get(AM + "/metrics").splitlines():
        m = re.match(r'(alertmanager_notifications_(?:failed_)?total)\{[^}]*integration="slack"[^}]*\} ([0-9.e+]+)', line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return {"sent": out.get("alertmanager_notifications_total", 0.0), "failed": out.get("alertmanager_notifications_failed_total", 0.0)}
