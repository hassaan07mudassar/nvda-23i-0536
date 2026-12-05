import numpy as np
import pandas as pd

FEATURES = ["ret_1", "ret_2", "ret_5", "ret_10", "vol_5", "vol_20", "ma5_ratio", "ma20_ratio",
            "volume_ratio", "body_ratio", "range_ratio"]


def build_dataset(bars):
    """Return (X, y) indexed by date. Row t uses only bars <= t (rolling/diff/shift(+k) only).
    y_t = 1 iff close_{t+1} > close_t (ties 0); the last row has y = NaN. Warm-up rows are dropped."""
    df = pd.DataFrame(bars).set_index("date")
    c, lc = df["close"], np.log(df["close"])
    r = lc.diff()
    rng = df["high"] - df["low"]
    X = pd.DataFrame(index=df.index)
    for k in (1, 2, 5, 10):
        X[f"ret_{k}"] = lc.diff(k)
    X["vol_5"] = r.rolling(5).std()
    X["vol_20"] = r.rolling(20).std()
    X["ma5_ratio"] = c / c.rolling(5).mean() - 1
    X["ma20_ratio"] = c / c.rolling(20).mean() - 1
    X["volume_ratio"] = np.log1p(df["volume"]) - np.log1p(df["volume"].rolling(20).mean())
    X["body_ratio"] = ((c - df["open"]) / rng).where(rng > 0, 0.0)
    X["range_ratio"] = rng / c
    nxt = c.shift(-1)
    y = (nxt > c).astype(float).where(nxt.notna())
    ok = X.notna().all(axis=1)
    return X[ok][FEATURES], y[ok]


def check_trained_through(trained_through, as_of):
    if trained_through > as_of:  # ISO dates compare lexicographically
        raise ValueError(f"leakage: trained_through {trained_through} > as_of {as_of}")
