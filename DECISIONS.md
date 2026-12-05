# DECISIONS.md

Why the system is built the way it is: choices, alternatives, thresholds, risks and what went wrong along the way.
All thresholds live in [src/policy.py](src/policy.py) and are **frozen**: nothing in `.env` can change them during replay.
Numbers below were measured in this repo; where something is only tested on synthetic data it says so.

## 1. Problem framing

Binary target: `UP = 1` iff `close[t+1] > close[t]`, ties are DOWN, the last visible row has no label. We output
`probability_up` and derive `direction = UP if p > 0.5`. Quality is judged by **Brier score** (what the grader uses) with
log-loss, accuracy and balanced accuracy reported alongside, always against the causal baseline (UP fraction of the last up to
60 labeled transitions, clipped to [0.05, 0.95]).

## 2. Data

- The provided `all_stocks_5yr.csv` holds 506 tickers; `src/data/prep.py` keeps `Name == "NVDA"` (1,259 rows,
  2013-02-08 to 2018-02-07), drops `Name` and sorts by date. The loader also accepts a plain 6-column `nvda.csv`.
- **Validation never repairs.** `src/data/validation.py` returns structured errors (`index, date, field, code, message`) for
  bad/duplicate/unsorted dates, non-finite or non-positive prices, `low <= open,close <= high` violations and non-integer or
  negative volume. Invalid data becomes an `INVALID_DATA` abstention, never an imputed row.
- **Malformed data is not drift.** An invalid snapshot skips the drift check entirely (`DRIFT_CHECK: SKIPPED_INVALID_DATA`),
  so a bad feed can neither trigger retraining nor pollute the history.
- **Snapshot reconciliation.** The latest snapshot is authoritative for the dates it covers. Earlier valid history is kept
  only for dates before the snapshot starts, so a repaired earlier bar replaces the old one and nothing is appended twice.
  The first raw snapshot of every event is archived and never overwritten.
- **DVC.** Two versions of `data/nvda.csv`: v1 (800 rows, md5 `8ec8df86...`) and v2 (1,259 rows, md5 `42b76342...`). The
  storage is a local folder, which is a limitation (section 9).

## 3. Features and model

Eleven causal features, all computed with trailing windows only: log returns over 1/2/5/10 days, 5- and 20-day return
volatility, close vs 5- and 20-day moving average, log volume vs its 20-day mean, candle body/range and range/close.

| Choice | Decision | Why |
|---|---|---|
| Split | Chronological: last 20% of labeled rows is the holdout; walk-forward `TimeSeriesSplit(5)` inside the training part picks the model | A random split would leak the future into training |
| Candidates | Logistic regression (C=0.1, standardized) and HistGradientBoosting (depth 3, 100 iters, L2) | Small and CPU-only; each fit takes seconds |
| Calibration | Sigmoid (Platt) with `TimeSeriesSplit(3)` | About 1.2k rows: isotonic would overfit |
| Final model | Winner refit on **all** labeled rows | Maximizes recent data; holdout numbers describe the same configuration fit on less data |

**Result (honest):** holdout of 248 sessions from 2017-02-13, model Brier 0.2457 vs baseline 0.2499 (skill +1.7%), log-loss
0.6845 vs 0.6931, accuracy 0.569 vs 0.540, balanced accuracy 0.500 vs 0.489. Walk-forward CV Brier is 0.2513 (HGB) and 0.2519
(logistic), i.e. no better than a constant 0.5. The model predicts UP almost always; its accuracy gain is the majority class.
Next-day direction of one stock is close to a coin flip, and we say so rather than tune until the number looks good.

`trained_through` is the date of the last close used in fitting, including the label's next-day close, and is checked to be
`<= as_of` before every prediction (otherwise the event abstains `MODEL_UNAVAILABLE`).

**Alternatives rejected:** LSTM/transformers (no GPU, 1.2k rows, nothing to gain); XGBoost/LightGBM (extra dependency for no
measured benefit); regression on returns then thresholding (we need calibrated probabilities); more features/hyper-parameter
search (would mostly fit noise on this sample size).

## 4. Drift detection

Reference = the last 500 feature rows up to the serving model's `trained_through`. Current = the latest 60 sessions. A
feature drifts only if **PSI > 0.25 (5 reference quantile bins) AND two-sample KS p < 0.01**; data drift = any feature.
At least 100 reference and 30 current rows are required, otherwise the verdict is `INSUFFICIENT`.

Features tested: `ret_1`, `abs_ret` (|return|, the volatility proxy), `volume_ratio` and `log_volume`.
`log_volume` additionally requires the window median to move by >= ln 2 (a doubling or halving).

**Why these and not others (measured):**
- First version used the rolling `vol_20` and the raw log-volume level. On pure iid noise `vol_20` raised false alarms in
  393 of 540 windows (73%): a 20-day rolling statistic is heavily autocorrelated, so 60 rows hold only about three
  independent points and PSI/KS over-trigger. On real NVDA adjacent windows the raw volume level fired in 97 of 138 (70%).
- Final set: iid false alarms 0-3 of 540 per feature; real NVDA adjacent windows 6/138 (`abs_ret`), 0 (`ret_1`,
  `volume_ratio`) and 8/138 for `log_volume` with the effect-size floor.
- Sensitivity (synthetic): a x4 volatility shift is detected after about 15-30 new sessions; a x5 volume shift is caught in
  175 of 200 runs at 30 sessions.

**Performance drift:** mean Brier over the last 30 matured predictions **of the serving model**, at least 20 required,
alert above 0.30 (0.25 is a no-skill forecast). Counting only the current model means a promotion resets the window.

**Abstention policy:** `DRIFT_UNSAFE` only when data drift **and** performance drift are both detected. Abstaining scores a
Brier loss of 1, worse than most wrong forecasts, so ordinary uncertainty or data drift alone never abstains.

## 5. Retraining and the promotion gate

- **Trigger:** any detected drift with no retrain pending or running and at least 10 new bars since the last attempt
  (the cooldown stops a persisting alert from retraining on every poll). It runs in a background thread; polling and
  predictions continue.
- **Insufficient data:** training needs 250 labeled rows and at least 20 labeled rows newer than the serving model's
  `trained_through`. Otherwise `RETRAIN_REQUESTED: BLOCKED_INSUFFICIENT_DATA` is logged once and training starts
  automatically when the data arrives (`resumed_after_block: true`).
- **Gate (fixed):** the candidate is fit on rows **before** the latest 60 labeled rows; the candidate and the incumbent are
  then scored on those same 60 rows. Promote only if (a) the window has >= 30 rows, (b) candidate Brier <= incumbent Brier
  minus 0.002, and (c) candidate Brier <= the baseline's Brier. With no incumbent only (c) applies. If the incumbent saw some
  window rows it has an advantage, which only makes promotion harder (conservative).
- **Promote:** write the new `model_manifest.json` (previous one kept as `model_manifest.prev.json`), hot-reload from disk
  with a SHA-256 check, log `PROMOTE` with old/new version and hash and the version actually serving.
  **Reject:** keep the incumbent, log `REJECT`, keep the candidate artifact and an MLflow run tagged `rejected`.
- **Fallback:** if the serving artifact is missing or fails its hash, the previous manifest is loaded instead.
- On synthetic regime-shift data the pipeline promoted a candidate (Brier 0.2625 vs the incumbent's 0.30) and rejected
  later ones. These numbers say the plumbing works, not that the model will beat the baseline on real data.

## 6. The agent and delivery

- Deterministic policy, not an LLM: FETCH, VALIDATE, DRIFT_CHECK, RETRAIN_REQUESTED, TRAIN, QUALITY_CHECK, PROMOTE, REJECT,
  PREDICT, SUBMIT, ABSTAIN, ERROR; every call is traced to `agent_events.jsonl`.
- **Exactly one decision per event.** The envelope is persisted before the POST; retries resend the stored payload
  (429/503/transport errors, honouring `Retry-After`, until `deadline_utc`); 401/403/409/422 are final and not retried. After a
  restart a stored decision or receipt always wins over recomputing. A new `SESSION_ID` starts with clean decision state but
  keeps the model and history.
- **Evidence never delays a prediction:** traces are appended locally at once and uploaded from a background queue with
  retries until the evidence cutoff; unsent envelopes are re-queued after a restart.
- **Config hygiene:** replay without `ROLL_NO`, `MARKET_API_URL`, `MARKET_API_TOKEN` or `SESSION_ID` exits at startup;
  offline mode has no client object at all and is tested with the network patched to fail.

## 7. Monitoring

Prometheus scrapes `/metrics`; alert rules fire on data-quality failures, drift, submission failures and a down target.
Alertmanager reads `SLACK_WEBHOOK_URL` from the environment at container start and writes it to a file inside the container
(`api_url_file`), so the webhook is in no committed file. We use an incoming webhook, not a bot token: it is what the
specification asks for and needs no OAuth scopes. Grafana is provisioned from files (datasource and a 9-panel dashboard).

## 8. Alternatives considered (infrastructure)

- **Airflow/Prefect:** not required, heavy for one polling loop; a thread in the app process is enough.
- **Separate worker container for the agent:** better isolation, but adds a second image and shared state; one process keeps
  `/agent/status`, metrics and state coherent.
- **Kubernetes/Minikube (bonus):** not attempted.
- **LLM-based agent:** unnecessary and would need paid keys; the rules are explicit and testable.

## 9. Risks and limitations

| Risk | Mitigation / status |
|---|---|
| Weak signal (Brier skill +1.7% on 248 rows, not significant) | Reported honestly; the baseline-relative gate stops a worse model from deploying |
| Few labels (about 1.2k rows) | Simple models, sigmoid calibration, conservative gate |
| Retrain churn: reference ends at the new `trained_through`, so drift can persist and retraining repeat every 10 bars | Cooldown; the gate keeps good models; not tuned further |
| Abstentions cost Brier 1 | Narrow `DRIFT_UNSAFE` rule |
| 90 s event window | Prediction path is light (one `predict_proba`); evidence is asynchronous |
| Instructor API shape taken from the spec only | Mock follows the contract; `Retry-After` is parsed as seconds only (HTTP-date ignored) |
| DVC remote is a folder committed to git (`dvc-storage/`, ~100 KB) | `dvc pull` verified from a fresh clone (v2; v1 via `git checkout 190fc5b -- data/nvda.csv.dvc`); not a real shared remote |
| Decisions were keyed by event id only | Found by the replay demo: a second session reusing `evt-0001` was answered from the first session's receipt without sending. Now keyed by session and event (regression test) |
| Evidence queue could drop items in a long outage; GET polls ignored `Retry-After` | Retries until the event deadline (or 30 min in practice); `Retry-After` honoured on GET; tests in `tests/test_emitter.py` |
| Kubernetes bonus | `k8s/app.yaml` verified on minikube, scaled to 3 pods in offline mode (`evidence/k8s_demo.md`); HPA metrics not verified; replay must be 1 replica |
| Thresholds calibrated on one real series plus synthetic regimes | Unknown false-alarm rate on instructor data |
| Synthetic tests rely on seeded outcomes | A library upgrade could shift a promote/reject result |

## 10. Debugging lessons

1. **Compose reads `KEY=   # comment` as the value.** `ROLL_NO` came through as the comment text. Fixed by putting comments on
   their own lines; found by running `docker compose config`, not by trusting python-dotenv.
2. **`vol_20` false alarms** (section 4): measured on noise before freezing thresholds instead of trusting "PSI > 0.25".
3. **Test fixture bug:** `synth()` produced non-chronological, partly invalid dates; earlier tests passed anyway. A new
   chronology assertion exposed it.
4. **A test that "passed" vacuously:** one retry test stubbed the delivery function, so the payload was never persisted; it
   was rewritten to exercise the real code path (long `Retry-After`).
5. **WSL shadowed Docker's ports.** A native Prometheus and Grafana in WSL held 9090/3000, so `localhost` queries hit them,
   not our containers. Our host ports are 19090/13000/19093/5001; always use `127.0.0.1`.
6. **Inherited health check.** The MLflow container reused the app image's health check (port 8000) and showed unhealthy.
7. **Session state leak:** a new replay session would inherit the previous session's "finished" flag. State is now tied to
   `SESSION_ID`.
8. **CRLF:** Windows checkouts would turn the `Makefile` into CRLF; `.gitattributes` forces LF.
9. **`make` is absent on Windows;** tests were run through WSL and inside the Docker image.
