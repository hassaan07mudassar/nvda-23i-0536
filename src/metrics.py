from prometheus_client import Counter, Gauge, Histogram

PREDICTIONS = Counter("nvda_predictions_total", "Accepted prediction records", ["status"])
VALIDATION_FAILURES = Counter("nvda_data_validation_failures_total", "Snapshots rejected by validation")
DRIFT = Gauge("nvda_drift_detected", "1 while drift is detected on the latest check")
RETRAINS = Counter("nvda_model_retrains_total", "Retraining attempts by outcome", ["outcome"])
LATENCY = Histogram("nvda_prediction_latency_seconds", "Event processing time, excluding polling",
                    buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30))
SUBMISSION_FAILURES = Counter("nvda_submission_failures_total", "Prediction submissions without a receipt")
# extras
DRIFT_STATISTIC = Gauge("nvda_drift_statistic", "Max PSI across monitored features on the latest check")
PERF_BRIER = Gauge("nvda_rolling_brier", "Mean Brier of recent matured predictions (serving model)")
MODEL_INFO = Gauge("nvda_model_info", "Serving model (value 1)", ["version"])
EVENTS = Counter("nvda_events_processed_total", "OPEN events processed")
LAST_EVENT_TS = Gauge("nvda_last_event_timestamp_seconds", "Unix time of the last processed event")

for s in ("PREDICTED", "ABSTAINED"):
    PREDICTIONS.labels(status=s)
for o in ("promoted", "rejected", "failed"):
    RETRAINS.labels(outcome=o)
DRIFT.set(0)

COUNTER_METRICS = {  # Agent.counters key -> metric child
    "predicted": PREDICTIONS.labels(status="PREDICTED"), "abstained": PREDICTIONS.labels(status="ABSTAINED"),
    "validation_failures": VALIDATION_FAILURES, "submission_failures": SUBMISSION_FAILURES,
    "promoted": RETRAINS.labels(outcome="promoted"), "rejected": RETRAINS.labels(outcome="rejected"),
    "failed": RETRAINS.labels(outcome="failed"),
}
