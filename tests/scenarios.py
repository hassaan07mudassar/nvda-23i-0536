import numpy as np
import pandas as pd


def regime(n_old, n_new, seed, signal=True):
    """n_old iid sessions, then a shifted regime: volatility x4, volume x5 and (signal) persistent trends."""
    r = np.random.default_rng(seed)
    n = n_old + n_new
    ret, s = np.zeros(n), 1
    for i in range(n):
        new = i >= n_old
        s = (s if r.random() < 0.9 else -s) if (new and signal) else (1 if r.random() < 0.5 else -1)
        ret[i] = s * abs(r.normal(0, 0.02 * (4 if new else 1)))
    c = 100 * np.exp(np.cumsum(ret))
    v = (r.lognormal(15, 0.3, n) * np.where(np.arange(n) >= n_old, 5, 1)).astype(int)
    d = pd.bdate_range("2020-01-01", periods=n).strftime("%Y-%m-%d")
    return [{"date": x, "open": float(c[i]), "high": float(c[i] * 1.01), "low": float(c[i] * 0.99),
             "close": float(c[i]), "volume": int(v[i])} for i, x in enumerate(d)]


def stream(agent, bars, start, until, deadline=None):
    """Feed growing snapshots offline; wait for any background retrain after each event (deterministic)."""
    alive = []
    for k in range(start, len(bars) + 1):
        agent.process_snapshot(f"e{k}", bars[k - 1]["date"], "2099-01-01", deadline, bars[:k])
        if agent.thread is not None and agent.thread.is_alive():
            alive.append(k)  # event returned while training was still running -> polling is not blocked
        agent.wait_retrain()
        if until(agent):
            return k, alive
    return None, alive
