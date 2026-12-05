import numpy as np
import pytest

from src.ml.features import build_dataset, check_trained_through
from src.ml.train import direction, fit_and_evaluate, predict_up


def synth(n=500, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return [{"date": f"{2020 + i // 365}-{(i % 365) // 31 + 1:02d}-{(i % 31) + 1:02d}", "open": c[i] * 0.999,
             "high": c[i] * 1.01, "low": c[i] * 0.99, "close": c[i], "volume": 1000 + i} for i in range(n)]


def test_features_causal_and_labels():
    bars = synth(120)
    X, y = build_dataset(bars)
    X2, y2 = build_dataset(bars[:100])  # truncating the future must not change past features
    assert X2.equals(X.loc[X2.index])
    assert np.isnan(y.iloc[-1]) and np.isnan(y2.iloc[-1])
    t = X.index[5]
    i = [b["date"] for b in bars].index(t)
    assert y[t] == float(bars[i + 1]["close"] > bars[i]["close"])


def test_tie_is_down():
    bars = synth(60)
    bars[41]["close"] = bars[40]["close"]
    _, y = build_dataset(bars)
    assert y[bars[40]["date"]] == 0.0


def test_trained_through_guard():
    check_trained_through("2025-03-05", "2025-03-06")
    with pytest.raises(ValueError):
        check_trained_through("2025-03-07", "2025-03-06")


def test_fit_predict_contract():
    bars = synth(400)
    r = fit_and_evaluate(bars)
    assert r["trained_through"] <= bars[-1]["date"]
    p = predict_up(r["model"], bars)
    assert 0 <= p <= 1 and direction(p) == ("UP" if p > 0.5 else "DOWN")
