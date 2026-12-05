"""Frozen decision criteria. Deliberately not read from env: replay must not be tunable. Rationale: DECISIONS.md."""
# Data drift: PSI (5 reference quantile bins) AND two-sample KS must both trip, to limit false alarms on small windows.
# Only ~independent daily features are tested. Rolling vol_20 and the raw log-volume level are autocorrelated, so a
# 60-row window holds few independent points: measured false alarms 73% (vol_20, iid noise) and 70% (log_volume, real
# NVDA adjacent windows) versus <=1% iid for the three ratio/return features below. log_volume is kept only with an
# effect-size floor (median moves by >= ln 2, a doubling/halving): real-data false alarms 6%, a x5 shift caught 88%.
DRIFT_FEATURES = ("ret_1", "abs_ret", "volume_ratio", "log_volume")
MIN_MEDIAN_SHIFT = {"log_volume": 0.693}
DRIFT_WINDOW = 60          # most recent sessions compared with the reference
DRIFT_MIN_WINDOW = 30      # fewer current rows -> no verdict
DRIFT_REF_ROWS = 500       # reference = last 500 feature rows up to the serving model's trained_through
DRIFT_MIN_REF = 100
PSI_BINS = 5
PSI_THRESHOLD = 0.25       # conventional "significant shift" level
KS_ALPHA = 0.01
# Performance drift: mean Brier of matured predictions by the serving model. 0.25 = no-skill constant forecast.
PERF_WINDOW = 30
PERF_MIN = 20
PERF_BRIER_THRESHOLD = 0.30
MIN_BARS_PREDICT = 30      # fewer valid bars -> INSUFFICIENT_DATA
# Retraining
RETRAIN_COOLDOWN_BARS = 10  # new bars required before the same persisting alert may retrain again
MIN_TRAIN_ROWS = 250        # labeled rows required to train at all
MIN_NEW_LABELS = 20         # labeled rows newer than the serving model's trained_through
# Promotion gate: candidate (fit before the window) vs incumbent on the same most recent labeled window
GATE_WINDOW = 60
GATE_MIN_WINDOW = 30
GATE_MARGIN = 0.002         # candidate Brier must beat incumbent by this much AND not exceed the baseline Brier
