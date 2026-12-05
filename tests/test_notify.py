import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from fastapi.testclient import TestClient

from src.agent.orchestrator import Agent
from src.api.app import create_app
from src.notify import check_url
from tests.scenarios import regime


class Receiver:
    def __init__(self, status=200):
        self.got = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.got.append((self.headers["X-NVDA-Event"], body))
                self.send_response(status)
                self.end_headers()

            def log_message(self, *a):
                pass

        self.srv = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_port}/hook"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def wait(self, n, t=10):
        end = time.time() + t
        while len(self.got) < n and time.time() < end:
            time.sleep(0.05)


@pytest.mark.parametrize("url", ["http://example.com/x", "https://127.0.0.1/x", "https://localhost/x", "https://10.0.0.5/x",
                                 "https://169.254.169.254/latest", "https://u:p@example.com/x", "ftp://example.com", "", "https://"])
def test_unsafe_urls_refused(url):
    assert check_url(url)


def test_subscribe_receives_confirmation_and_each_prediction(tmp_path, monkeypatch):
    monkeypatch.setenv("NOTIFY_ALLOW_PRIVATE", "1")
    rx = Receiver()
    a = Agent("offline", "23I-0536", tmp_path / "ev", tmp_path / "m")
    c = TestClient(create_app(a))
    assert "Latest prediction" in c.get("/").text
    assert c.post("/subscribe", json={"url": rx.url}).json() == {"subscribed": True}
    rx.wait(1)
    assert rx.got[0][0] == "subscribed"
    bars = regime(320, 2, 9, signal=False)
    a.history = bars[:320]
    a.ensure_model()
    p = a.process_snapshot("e1", bars[320]["date"], "2099-01-01", None, bars[:321])
    rx.wait(2)
    assert rx.got[1] == ("prediction", p)
    assert c.post("/unsubscribe", json={"url": rx.url}).json() == {"unsubscribed": True}
    assert Agent("offline", "23I-0536", tmp_path / "ev", tmp_path / "m").notifier.urls == []  # persisted removal


def test_api_refuses_unsafe_url_and_survives_dead_receiver(tmp_path, monkeypatch):
    a = Agent("offline", "23I-0536", tmp_path / "ev", tmp_path / "m")
    c = TestClient(create_app(a))
    r = c.post("/subscribe", json={"url": "https://127.0.0.1/x"})
    assert r.status_code == 422 and not r.json()["subscribed"]
    monkeypatch.setenv("NOTIFY_ALLOW_PRIVATE", "1")
    a.notifier.retries = 0
    assert c.post("/subscribe", json={"url": "http://127.0.0.1:9/hook"}).status_code == 200  # nothing listens there
    bars = regime(320, 2, 9, signal=False)
    a.history = bars[:320]
    a.ensure_model()
    assert a.process_snapshot("e1", bars[320]["date"], "2099-01-01", None, bars[:321])["status"] == "PREDICTED"
    assert a.notifier.urls == ["http://127.0.0.1:9/hook"]  # a failing subscriber never blocks or breaks the prediction
