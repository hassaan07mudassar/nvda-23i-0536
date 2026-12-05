# NVDA Market Intelligence

A self-operating ML service that estimates the probability that NVDA closes higher on the next trading session, serves it
over a REST API, submits it automatically during a replay session, watches itself for drift and malformed data, retrains
when needed and only deploys a new model if it passes a fixed quality gate. This is a simulated research service, **not
investment advice** (see [Limitations](#limitations)).

**Live deployment:** https://nvda-app.agreeablecliff-d782f44a.polandcentral.azurecontainerapps.io (see [Live deployment](#live-deployment-azure))

Docs: [PLAN.md](PLAN.md) (plan and its evolution) · [DECISIONS.md](DECISIONS.md) (choices, thresholds, risks, lessons) ·
[SPEC.md](SPEC.md) (assignment) · [challenge.md](challenge.md) (lab exercise).

## Quick start

Requirements: Docker with Compose v2. For running things outside Docker: Python 3.12.

```bash
cp .env.example .env          # then edit .env: set ROLL_NO (string, keep leading zeroes) and, for Slack alerts, SLACK_WEBHOOK_URL
docker compose up --build -d  # app, mlflow, prometheus, alertmanager, grafana
curl http://127.0.0.1:8000/ready
```

The development CSV must exist as `data/nvda.csv` (it is mounted read-only at `/data/nvda.csv`). It is DVC-tracked:
`python -m src.data.prep all_stocks_5yr.csv data/nvda.csv` rebuilds it from the original file, or `dvc pull` restores a
snapshot if the DVC storage is available (see [Limitations](#limitations)).

On first start the app trains its initial model (a few seconds) and logs it to MLflow; later starts reload it from the
`models`/`evidence` volumes. `docker compose down` keeps all named volumes; `docker compose down -v` deletes them.

| Service | URL (use `127.0.0.1`, not `localhost`) |
|---|---|
| App / API | http://127.0.0.1:8000 |
| MLflow | http://127.0.0.1:5001 |
| Prometheus | http://127.0.0.1:19090 |
| Alertmanager | http://127.0.0.1:19093 |
| Grafana (dashboard "NVDA Market Intelligence — Operations", anonymous viewer) | http://127.0.0.1:13000 |

Non-default host ports avoid clashes with other local services (a WSL Prometheus/Grafana, port 5000). Container-to-container
ports are the usual ones.

## Modes

Chosen only by `DATA_MODE` in `.env`; the start command is the same.

- `offline` (default): uses the CSV only and never contacts the instructor API.
- `replay`: polls the instructor API and submits predictions and evidence. Needs `ROLL_NO`, `MARKET_API_URL`
  (base URL, no `/v1`), `MARKET_API_TOKEN` and `SESSION_ID`; the app exits at startup with a clear error if any is missing.

Other settings: `POLL_SECONDS`, `BARS_LIMIT` (1-1500), `EVIDENCE_PATH`, `SLACK_WEBHOOK_URL`. Drift thresholds and quality
gates are deliberately **not** configurable (frozen in `src/policy.py`).

## Commands

```bash
make test    # pytest: 47 tests, about 2 minutes (they train small models)
make train   # train on DATASET_PATH, log to MLflow, write models/<version>.joblib and evidence/model_manifest.json
```

Inside the deployment: `docker compose run --rm --no-deps app make test` and `docker compose exec app make train`.
`make train` replaces the manifest, so restart the app afterwards to serve the new model. `make` is not installed on plain
Windows; use WSL or the container.

## API (port 8000)

| Endpoint | Response |
|---|---|
| `GET /health` | `{status:"ok", roll_no}` |
| `GET /ready` | 200 `{ready:true, model_version}`, or 503 until a model is loaded |
| `GET /prediction/latest` | last attempted prediction envelope, or 404 before the first |
| `GET /agent/status` | `{roll_no, last_event_id, state, last_action, model_version, drift_detected, last_receipt_id}` |
| `GET /metrics` | Prometheus text: `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`, `nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`, plus drift statistic, rolling Brier, model info |

Agent `state` values: `STARTING`, `WAITING`, `PROCESSING`, `IDLE`, `CLOSED`, `FINISHED`, `OFFLINE_READY`.

## Architecture

```
 instructor API (replay only)            +----------------------- app container (FastAPI :8000) -----------------------+
   /v1/session /v1/bars  ------poll----> | Agent loop: FETCH > VALIDATE > DRIFT_CHECK > PREDICT > SUBMIT                |
   /v1/predictions  <----POST----------- |   MarketClient (persist-before-send, retries, receipts)                      |
   /v1/agent-events <----POST----------- |   Emitter: agent_events.jsonl + background evidence uploads                  |
                                         |   drift (PSI+KS, rolling Brier) -> background retrain -> gate -> PROMOTE/REJECT |
                                         |   model: calibrated logistic / HistGradientBoosting, hot-reloaded            |
                                         +--------+-----------------------------+-----------------------------------------+
                                       volumes: evidence, models      /metrics |            MLflow server (runs, artifacts)
                                         Prometheus --alerts--> Alertmanager --webhook--> Slack     Grafana dashboard
```

| Path | Role |
|---|---|
| `src/data/` | CSV loading, validation (never repairs), canonical SHA-256 |
| `src/ml/` | causal features, training/evaluation/MLflow, drift statistics |
| `src/policy.py` | frozen thresholds and gate criteria |
| `src/client/` | instructor API client and durable submission/evidence store |
| `src/agent/` | orchestrator (policy, retrain, promotion) and async evidence emitter |
| `src/api/`, `src/main.py`, `src/metrics.py` | REST API, entry point, Prometheus metrics |
| `monitoring/` | Prometheus, alert rules, Alertmanager and Grafana provisioning |
| `tests/` | pytest suite and `mock_server.py`, a local mock of the instructor API |
| `scripts/` | `demo_replay.py` (replay simulation), `slack_alert_proof.py` |
| `evidence/` | model manifest, replay simulation exports, Slack delivery evidence |

Runtime files in the `evidence` volume: `predictions.jsonl`, `agent_events.jsonl`, `agent_receipts.jsonl`, raw snapshots,
`state/`, `model_manifest.json` (+ `.prev.json`), `final_metrics.json`.

## Verifying it end to end

```bash
python scripts/demo_replay.py        # stack -> replay mode against the local mock, 23 cross-checks, exports to evidence/replay_demo/
python scripts/slack_alert_proof.py  # real Alertmanager -> Slack alert, writes evidence/slack_alert_evidence.md
python scripts/check_dashboard.py    # runs all Grafana panel queries over 30 min, writes evidence/grafana_panels.json
```

Data: `dvc pull` restores the current snapshot from the committed `dvc-storage/`. Experiment runs are exported in
`evidence/mlflow_export.json` (two runs on two data snapshots). Kubernetes: `k8s/app.yaml` (see its header for prerequisites;
keep one replica in replay mode).


## CI/CD

`.github/workflows/ci.yml` runs `make test` and builds the image on every push and pull request. On pushes to `main` (and
`v*` tags) it also publishes to `ghcr.io/<owner>/<repo>` using only the built-in `GITHUB_TOKEN`, tagged `1.0.<run number>`,
`latest` and the short commit SHA. The package may need to be made visible to the instructor in the repository's package
settings.

## Live deployment (Azure)

https://nvda-app.agreeablecliff-d782f44a.polandcentral.azurecontainerapps.io — Azure Container Apps (Poland Central, 1 replica),
running the GHCR image in **offline mode** with the committed model. It serves the page with the **Get notified** popup,
`/health`, `/ready`, `/prediction/latest`, `/metrics`. Offline mode makes no predictions on its own, so subscribers get the
confirmation POST; real predictions flow only in replay mode with the instructor feed. Webhook URLs are kept on the
container's local disk and are lost if the replica restarts. Redeploy: `az containerapp update -n nvda-app -g nvda-rg --image ghcr.io/hassaan07mudassar/nvda-23i-0536:latest`.

## Get notified (webhooks)

Optional. `POST /subscribe {"url": "https://..."}` (or the popup on `/`) registers a webhook; every new prediction is POSTed
there as JSON with header `X-NVDA-Event: prediction`. `POST /unsubscribe` removes it. Only public https hosts are accepted
(no redirects, no private addresses), at most 20 subscribers, 3 delivery attempts, no payload signing.

## Limitations

- **Uncertainty.** Next-day direction is close to a coin flip. On the 2017-2018 holdout the model's Brier score was 0.2457 vs
  0.2499 for the baseline (about 1.7% better, not statistically significant) and its balanced accuracy was 0.50. Treat
  `probability_up` as a weak, calibrated estimate, not a signal to act on.
- **Data availability.** Predictions depend on the instructor's feed. Malformed data leads to an explicit abstention rather
  than a guess; missing or late data cannot be recovered. About 1.2k rows is little for any model.
- **Drift.** Markets change regime. Drift detection uses thresholds calibrated on one historical series plus synthetic
  shifts; its false-alarm rate on other data is unknown. A retrained model can still be worse than the one it replaces; the
  gate reduces that risk but does not remove it.
- **No guarantee of returns.** Nothing here is investment advice, an execution system or a promise of profit. No real money
  or trading is involved.
- **Engineering.** The agent runs in a single process; the DVC storage is local (a fresh clone cannot `dvc pull` yet);
  GitHub Actions and GHCR publishing are written but unverified until the first push; the Kubernetes bonus is not implemented.
