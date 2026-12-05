"""Optional customer webhooks: POST every new prediction envelope to URLs people subscribed.

The URLs are user-supplied, so the server only calls public https hosts (SSRF guard), never follows redirects, and
checks the address again at send time. NOTIFY_ALLOW_PRIVATE=1 lifts the guard for local tests only.
"""
import ipaddress
import json
import os
import queue
import socket
import threading
from pathlib import Path
from urllib.parse import urlparse

import requests

MAX_SUBSCRIBERS = 20


def check_url(url):
    """Return None if the URL is safe to call, else the reason it is not."""
    u = urlparse(url if isinstance(url, str) else "")
    relaxed = os.environ.get("NOTIFY_ALLOW_PRIVATE") == "1"
    if u.scheme != "https" and not (relaxed and u.scheme == "http"):
        return "webhook URL must start with https://"
    if not u.hostname or len(url) > 500 or u.username or u.password:
        return "webhook URL is not valid"
    if relaxed:
        return None
    try:
        addrs = {ipaddress.ip_address(a[4][0]) for a in socket.getaddrinfo(u.hostname, u.port or 443)}
    except (OSError, ValueError):
        return "webhook host does not resolve"
    if not addrs or any(not ip.is_global for ip in addrs):
        return "webhook host must be a public address"
    return None


class Notifier:
    def __init__(self, path, timeout=5, retries=2):
        self.path, self.timeout, self.retries = Path(path), timeout, retries
        self.lock = threading.Lock()
        self.urls = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else []
        self.q = queue.Queue()
        self.delivered = self.failed = 0
        threading.Thread(target=self._loop, daemon=True, name="notifier").start()

    def _save(self):
        self.path.write_text(json.dumps(self.urls), encoding="utf-8")

    def add(self, url):
        """Returns None when subscribed, else the reason it was refused."""
        err = check_url(url)
        with self.lock:
            if err is None and url not in self.urls:
                if len(self.urls) >= MAX_SUBSCRIBERS:
                    return "subscriber limit reached"
                self.urls.append(url)
                self._save()
        return err

    def remove(self, url):
        with self.lock:
            found = url in self.urls
            self.urls = [u for u in self.urls if u != url]
            self._save()
        return found

    def send(self, event, payload, urls=None):
        for url in urls or list(self.urls):
            self.q.put((url, event, payload))  # delivery happens off the prediction path

    def _loop(self):
        while True:
            url, event, payload = self.q.get()
            ok = False
            for _ in range(self.retries + 1):
                try:
                    if check_url(url) is None:
                        r = requests.post(url, json=payload, timeout=self.timeout, allow_redirects=False,
                                          headers={"X-NVDA-Event": event})
                        ok = 200 <= r.status_code < 300
                except requests.RequestException:
                    pass
                if ok:
                    break
                threading.Event().wait(1)
            self.delivered += ok
            self.failed += not ok
