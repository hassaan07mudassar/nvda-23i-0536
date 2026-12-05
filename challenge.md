# challenge.md — individualized engineering exercise

> Exercise text and issue time are left blank on purpose. Everything below is measured from this repository's own
> evidence files. No secrets are included.

## 1. The exercise

- Issued at (UTC):
- Exercise text:

## 2. My hypothesis / diagnosis

Next-day NVDA direction is close to a coin flip, so I expect the model to beat the causal baseline only slightly, and I
expect the service to stay correct (valid envelopes, abstentions on bad data, no duplicate submissions) even when
predictions are weak. This would be wrong if the holdout Brier score were no better than the baseline, if a malformed
snapshot produced a prediction instead of an abstention, or if a second session reused an old receipt.

## 3. How I investigated

| # | What I did (command / file) | What I observed |
|---|---|---|
| 1 | `python -m src.ml.train` (v2 data, 1259 rows), manifest `evidence/model_manifest.json` | Model `nvda-385225e6abee` (HistGradientBoosting), trained through 2018-02-07, MLflow run `d7ee233c` |
| 2 | Same command on the v1 snapshot (800 rows) restored with `dvc pull`; `evidence/mlflow_export.json` | Second run `26f7a7ff`: holdout Brier 0.2485 vs baseline 0.2515 (skill +1.2%) |
| 3 | `python scripts/demo_replay.py` (session `demo-1796460366`) | 23/23 checks passed; 3 events submitted, all receipts stored |
| 4 | `python scripts/check_dashboard.py` | All 9 Grafana panel queries returned series (`evidence/grafana_panels.json`) |
| 5 | `python scripts/slack_alert_proof.py` | Alertmanager Slack notifications 3 -> 4, failed 0 (`evidence/slack_alert_evidence.md`) |
| 6 | `python -m pytest -q` | 63 passed |

## 4. Evidence

```text
Holdout (248 rows from 2017-02-13)         model     baseline
  Brier                                    0.2457    0.2499      skill +1.69%
  log loss                                 0.6845    0.6931
  accuracy                                 0.5685    0.5403
  balanced accuracy                        0.5000    0.4887

Replay demo predictions (evidence/replay_demo/summary.json)
  evt-0001  ABSTAINED  INVALID_DATA (negative volume)  receipt 9f1c8a72...
  evt-0002  PREDICTED  OK  probability_up 0.5502       receipt cbf51cca...
  evt-0003  PREDICTED  OK  probability_up 0.5512       receipt 1df15698...
Final metrics: predicted 2, abstained 1, validation_failures 1, submission_failures 0,
  coverage 0.667, 2 labels matured, Brier 0.3033 (only 2 labels, not meaningful)
Alerts: NvdaDataQualityFailure fired in Prometheus and reached Alertmanager's slack receiver; Slack sent 4 -> 5, failed 0
```

Files: `evidence/model_manifest.json`, `evidence/mlflow_export.json`, `evidence/replay_demo/`,
`evidence/grafana_panels.json`, `evidence/slack_alert_evidence.md`, `evidence/k8s_demo.md`.

## 5. Root cause

The model's edge is small because the signal is weak: Brier skill of +1.7% on 248 rows is not statistically
significant (`DECISIONS.md` section 9). Separately, the replay demo exposed a real defect: stored decisions were keyed by
event id only (`src/client/market_api.py`, `_pending`), so a new session reusing `evt-0001` was answered from an old
receipt and never sent.

## 6. Fix or recommendation

- Commit(s): `8fb2eb3` (decisions keyed by session and event, with a regression test in `tests/test_client.py`);
  `f5ba725` (evidence delivery retries through long outages; `Retry-After` honoured on GET polls).
- Not changed: the promotion gate and drift thresholds stay frozen (`src/policy.py`); `probability_up` should be treated as
  a weak calibrated estimate, not a trading signal.

## 7. Verification

- `python -m pytest -q`: 63 passed, including `test_new_session_reusing_event_id_is_sent_not_answered_from_old_receipt`
  and `tests/test_emitter.py`.
- Before the fix the demo failed at "prediction for evt-0001"; after it, `demo_replay.py` passed 23/23.
- Fresh clone: `dvc pull` restores the v2 data; GitHub Actions is green for the pushed commits.

## 8. Limits and what I did not check

- The real instructor API contract is assumed from the spec; a live replay has not been run.
- Grafana rendering was not viewed in a browser; only the panel queries were run.
- The Kubernetes HPA never triggered (no metrics-server); the Azure deployment runs offline, so it makes no predictions
  of its own and webhook delivery was tested only against a local receiver.
- Holdout skill is small and not significant; the demo's Brier of 0.3033 rests on 2 labels.
- GHCR package visibility for the instructor is unconfirmed.

## 9. Reflection on AI assistance

The AI's first evidence emitter dropped items after about 20 retries and ignored `Retry-After` on GET polls; the
long-outage tests showed it. It also assumed a new session could safely reuse an event id; the replay demo showed
otherwise. Several of its early tests were vacuous (an `or True` assertion) and were caught on review. Its demo alert check
depended on how long the demo ran and failed once the alert window expired. All of these are recorded in `prompts.jsonl`.
