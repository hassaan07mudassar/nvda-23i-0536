import os
import threading
from contextlib import asynccontextmanager

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest


class Webhook(BaseModel):
    url: str


def create_app(agent, start_agent=False):
    """start_agent=True launches the agent loop (replay listener, or offline warm-up) when the server boots."""
    @asynccontextmanager
    async def lifespan(app):
        if start_agent:
            threading.Thread(target=agent.run, daemon=True, name="agent").start()
        yield
        agent.stop.set()

    app = FastAPI(title="NVDA Market Intelligence", lifespan=lifespan)

    @app.get("/", response_class=HTMLResponse)
    def home():
        return (Path(__file__).parent / "index.html").read_text(encoding="utf-8")

    @app.post("/subscribe")
    def subscribe(w: Webhook):
        err = agent.notifier.add(w.url)
        if err:
            return JSONResponse({"subscribed": False, "error": err}, status_code=422)
        agent.notifier.send("subscribed", {"event": "subscribed", "message": "You will receive each new NVDA prediction here."},
                            urls=[w.url])
        return {"subscribed": True}

    @app.post("/unsubscribe")
    def unsubscribe(w: Webhook):
        return {"unsubscribed": agent.notifier.remove(w.url)}

    @app.get("/health")
    def health():
        return {"status": "ok", "roll_no": agent.roll_no}

    @app.get("/ready")
    def ready():
        mv = agent.manifest["model_version"] if agent.manifest else None
        ok = agent.model is not None and os.access(agent.dir, os.W_OK)
        return JSONResponse({"ready": ok, "model_version": mv}, status_code=200 if ok else 503)

    @app.get("/prediction/latest")
    def latest():
        p = agent.state.get("last_payload")
        return p if p else JSONResponse({"error": "no prediction attempted yet"}, status_code=404)

    @app.get("/agent/status")
    def status():
        return agent.status

    @app.get("/metrics")
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
