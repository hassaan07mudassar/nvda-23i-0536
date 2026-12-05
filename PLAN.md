# PLAN.md — NVDA Market Intelligence

Initial plan (v0). Evolution is recorded in Git history and appended under "Changelog".

## 0. Workspace findings
- `all_stocks_5yr.csv`: 619,040 rows, **506 tickers**, columns `date,open,high,low,close,volume,Name`. The spec describes an NVDA-only CSV, so ingestion must filter `Name == "NVDA"` and drop `Name`. NVDA: 1,259 rows, 2013-02-08 → 2018-02-07 (values illustrative of split basis; use as supplied, no re-adjustment).
- Also present: `mlflow.db` (stale, git-ignored), Prometheus tarball (not needed; use the image), `README (1).md` (the spec).
- Tooling here: Python 3.12, Docker 29, DVC 3.67.

## 1. Constraints
NVDA only; CPU only; no paid LLM; `ROLL_NO` etc. from env (string); no hardcoded dates/credentials; offline mode never calls the instructor API; replay obeys server `poll_seconds`, deadlines, idempotent submissions.

## 2. Architecture (single app container + support services via Compose)
`app` (FastAPI :8000 + background agent thread) · `mlflow` · `prometheus` · `alertmanager` · `grafana`. Named volumes: `evidence`, `models`, `mlruns`, `prom-data`, `grafana-data`.

## 3. Module boundaries (`src/`)
| Module | Responsibility |
|---|---|
| `config.py` | Read env, validate (replay requires URL/token/session), frozen decision constants live in `policy.py`, not env |
| `data.py` | Load CSV (filter NVDA), normalize, **validate** (OHLC, dupes, order, nulls, volume), canonical JSON + sha256 |
| `features.py` | Past-only features from bars up to t (returns, vol, volume z, range, momentum); labels built separately with shift(-1) |
| `model.py` | Train/evaluate/save/load; model sha256; chronological split |
| `registry.py` | Model versions, promotion record, fallback pointer (serving model on disk + MLflow) |
| `drift.py` | Data drift + performance drift statistics |
| `policy.py` | Frozen thresholds and quality gate (inspectable, justified in DECISIONS.md) |
| `market_client.py` | Replay HTTP client: session/bars/predictions/agent-events, retry/Retry-After, no token logging |
| `store.py` | JSONL logs, pending-payload/receipt store (restart-safe), raw snapshot archive |
| `agent.py` | Event loop and tool-choice policy: FETCH→VALIDATE→DRIFT_CHECK→(RETRAIN)→PREDICT→SUBMIT; ABSTAIN/ERROR paths |
| `api.py` | /health /ready /prediction/latest /metrics /agent/status |
| `metrics.py` | Prometheus metrics (required names + extras) |
| `cli.py` | `train`, `serve`, entry points for `make` |

## 4. ML approach
- Target: next-close > close (ties DOWN); last row unlabeled.
- Baseline: historical UP fraction (matches grader baseline, clipped [0.05, 0.95]).
- Candidate: regularized logistic regression on standardized lagged-return/volatility/volume features; compare with a small gradient-boosting model. Pick by walk-forward (expanding-window) log loss/Brier vs baseline; calibrate probabilities. Expect small edge; honesty about it goes in DECISIONS.md.
- Leakage control: features use only rows ≤ t; scalers fit on train folds only; `trained_through` = latest label date used ≤ as_of.
- Metrics: Brier, log loss, accuracy, balanced accuracy, coverage.

## 5. Drift and retraining policy
- Data drift: PSI or KS test of recent window (e.g. last 60 sessions) of returns/volatility/volume against training reference; min sample sizes required. Malformed data is a quality issue, not drift.
- Performance drift: rolling Brier on matured labels vs baseline/training Brier; only when labels mature.
- Any new actionable alert → automatic `RETRAIN_REQUESTED`. Insufficient labeled data → record blocked attempt, auto-resume later.
- Gate: candidate promoted only if its past-only holdout Brier beats incumbent by a fixed margin and beats baseline; else REJECT and keep incumbent (fallback retained). All outcomes logged and posted as evidence.
- Abstain with reason codes INVALID_DATA / INSUFFICIENT_DATA / MODEL_UNAVAILABLE / DRIFT_UNSAFE only when unsafe.

## 6. Monitoring stack
Prometheus scrapes `app:8000/metrics`; Grafana dashboard (data quality, drift, submissions, latency, model lifecycle); Alertmanager → Slack via `SLACK_WEBHOOK_URL` (rules on validation failures and drift); redacted delivery evidence saved under `evidence/`.

## 7. Testing strategy (pytest)
Data quality/validation; date & label leakage; prediction contract (direction rule, probability bounds, hashes); duplicate/idempotent submission; promotion vs rejection/fallback; drift trigger → retrain; replay agent against a local mock of the contract (OPEN/CLOSED/409/429/503, repaired bars). CI runs these on fresh build.

## 8. Milestones (order)
1. Repo skeleton + PLAN (this commit)
2. `config`, `data` + validation tests; DVC snapshot v1 (NVDA extract) and v2 (changed)
3. `features`/`model`/evaluation + MLflow runs; first model promoted
4. `api` + `metrics`; Dockerfile + Compose boots offline
5. `store`, `market_client`, mock server, `agent` (offline then replay); idempotency tests
6. `drift` + retrain + gate + fallback; demonstrate promote and reject
7. Prometheus/Grafana/Alertmanager→Slack; capture evidence
8. GitHub Actions (test, build, GHCR publish); README, DECISIONS, challenge.md, submission.json, prompts.jsonl
9. Bonus (only if time): Minikube

## Risks
Small data (~1.2k rows) → weak signal, noisy gate; mitigate with simple models and conservative gate. Replay deadline (90s) → keep predict path light, upload evidence async. Restart mid-event → persist payload before POST.

## Changelog
- v0: initial plan.
- v1 (data + model): NVDA extraction implemented in prep (README spec assumed an NVDA-only CSV); DVC snapshots v1 (800 rows) and v2 (1,259 rows); model family chosen
  by walk-forward CV, final model refit on all labeled rows; version = first 12 hex chars of the model SHA-256.
- v2 (agent): drift features changed from `vol_20`/raw volume level to `ret_1`, `abs_ret`, `volume_ratio`, `log_volume`
  (with an effect-size floor) after measuring 70%+ false alarms; `DRIFT_UNSAFE` narrowed to data AND performance drift.
- v3 (platform): single-process agent inside the API container; Alertmanager reads the Slack webhook from the environment at
  start; host ports remapped (5001/19090/13000/19093) after WSL services shadowed 9090/3000.
- v4 (delivery): CI/CD to GHCR, DECISIONS.md, README, submission files. Kubernetes bonus dropped.
