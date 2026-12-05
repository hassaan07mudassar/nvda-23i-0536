"""Drift statistics. Inputs are VALIDATED bars only: malformed data is a validation failure handled upstream,
never a drift signal, so nothing here accepts or repairs invalid rows."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import policy as P
from src.ml.features import build_dataset


def drift_frame(bars):
    """ret_1, |ret_1| (volatility proxy), volume_ratio and log-volume level, indexed by date."""
    X, _ = build_dataset(bars)
    vol = pd.Series({b["date"]: b["volume"] for b in bars}).reindex(X.index).astype(float)
    return X.assign(abs_ret=X["ret_1"].abs(), log_volume=np.log1p(vol))[list(P.DRIFT_FEATURES)]


def psi(ref, cur, bins=P.PSI_BINS):
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    frac = lambda x: np.clip(np.bincount(np.searchsorted(edges, x, side="right"), minlength=len(edges) + 1) / len(x),
                             1e-4, None)
    r, c = frac(np.asarray(ref)), frac(np.asarray(cur))
    return float(np.sum((c - r) * np.log(c / r)))


def data_drift(ref, cur):
    cur = cur.iloc[-P.DRIFT_WINDOW:]
    out = {"detected": False, "statistic": None, "threshold": P.PSI_THRESHOLD, "ks_alpha": P.KS_ALPHA,
           "window": len(cur), "ref_rows": len(ref), "features": {}, "drifted_features": [], "status": "OK"}
    if len(ref) < P.DRIFT_MIN_REF or len(cur) < P.DRIFT_MIN_WINDOW:
        out["status"] = "INSUFFICIENT"
        return out
    for f in P.DRIFT_FEATURES:
        p, ks = psi(ref[f], cur[f]), float(ks_2samp(ref[f], cur[f]).pvalue)
        shift = float(abs(cur[f].median() - ref[f].median()))
        hit = bool(p > P.PSI_THRESHOLD and ks < P.KS_ALPHA and shift >= P.MIN_MEDIAN_SHIFT.get(f, 0))
        out["features"][f] = {"psi": p, "ks_p": ks, "median_shift": shift, "drifted": hit}
        if hit:
            out["drifted_features"].append(f)
    out["statistic"] = max(v["psi"] for v in out["features"].values())
    out["detected"] = bool(out["drifted_features"])
    return out


def brier(p, y):
    return float((p - y) ** 2)


def perf_drift(briers):
    """Mean Brier over the last PERF_WINDOW matured predictions of the serving model."""
    w = list(briers)[-P.PERF_WINDOW:]
    out = {"detected": False, "statistic": None, "threshold": P.PERF_BRIER_THRESHOLD, "window": len(w), "status": "OK"}
    if len(w) < P.PERF_MIN:
        out["status"] = "INSUFFICIENT"
        return out
    out["statistic"] = float(np.mean(w))
    out["detected"] = bool(out["statistic"] > P.PERF_BRIER_THRESHOLD)
    return out
