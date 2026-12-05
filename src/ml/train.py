import hashlib
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data.prep import load_bars
from src.data.validation import canonical_sha256, validate_bars
from src.ml.features import build_dataset, check_trained_through

HOLDOUT_FRAC = 0.2
BASELINE_WINDOW = 60
SEED = 0


def direction(p):
    return "UP" if p > 0.5 else "DOWN"


def candidates():
    return {
        "logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
        "hgb": lambda: HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=100,
                                                      l2_regularization=1.0, random_state=SEED),
    }


def calibrated(est):
    return CalibratedClassifierCV(est, method="sigmoid", cv=TimeSeriesSplit(3))


def baseline_probs(y):
    """P(UP) at row t = UP fraction of up to 60 labels already matured at t (labels of rows < t)."""
    return y.shift(1).rolling(BASELINE_WINDOW, min_periods=1).mean().fillna(0.5).clip(0.05, 0.95)


def metrics(y, p):
    return {"brier": brier_score_loss(y, p), "log_loss": log_loss(y, p, labels=[0, 1]),
            "accuracy": accuracy_score(y, p > 0.5), "balanced_accuracy": balanced_accuracy_score(y, p > 0.5)}


def fit_and_evaluate(bars, holdout_n=None):
    """Select a candidate by walk-forward CV on the train part, evaluate on the later holdout,
    then refit the winner on all labeled rows. No MLflow / disk side effects."""
    X, y = build_dataset(bars)
    last_label_row = y.dropna().index[-1]
    X, y = X.loc[:last_label_row], y.loc[:last_label_row]
    cut = len(X) - holdout_n if holdout_n else int(len(X) * (1 - HOLDOUT_FRAC))
    Xtr, ytr, Xho, yho = X.iloc[:cut], y.iloc[:cut], X.iloc[cut:], y.iloc[cut:]

    cv = {}
    for name, mk in candidates().items():
        scores = []
        for a, b in TimeSeriesSplit(5).split(Xtr):
            m = calibrated(mk()).fit(Xtr.iloc[a], ytr.iloc[a])
            scores.append(brier_score_loss(ytr.iloc[b], m.predict_proba(Xtr.iloc[b])[:, 1]))
        cv[name] = float(np.mean(scores))
    best = min(cv, key=cv.get)

    ho_model = calibrated(candidates()[best]()).fit(Xtr, ytr)
    p_ho = ho_model.predict_proba(Xho)[:, 1]
    p_base = baseline_probs(y).loc[Xho.index].to_numpy()
    m_model, m_base = metrics(yho, p_ho), metrics(yho, p_base)

    final = calibrated(candidates()[best]()).fit(X, y)
    # last labeled row's label uses the next bar's close, so the latest date used in fitting is the final bar
    dates = [b["date"] for b in bars]
    trained_through = dates[dates.index(last_label_row) + 1]
    check_trained_through(trained_through, dates[-1])
    return {"model": final, "family": best, "cv_brier": cv, "holdout_model": m_model,
            "holdout_baseline": m_base, "n_train": cut, "n_holdout": len(Xho),
            "holdout_start": Xho.index[0], "X_holdout": Xho, "y_holdout": yho, "trained_through": trained_through,
            "brier_skill": 1 - m_model["brier"] / m_base["brier"]}


def predict_up(model, bars):
    """probability_up for the latest bar (features use only bars <= as_of)."""
    X, _ = build_dataset(bars)
    if X.index[-1] != bars[-1]["date"]:
        raise ValueError("latest bar has no complete features")
    return float(model.predict_proba(X.iloc[[-1]])[0, 1])


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def log_candidate(bars, r, models_dir, dvc_md5=None, tags=None):
    """Save the candidate artifact and log an MLflow run. Returns its manifest dict. MLflow trouble is recorded in
    the manifest, not raised, so a tracking outage cannot block a model that already passed its gate."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp = models_dir / f"candidate-{os.getpid()}-{id(r)}.joblib"
    joblib.dump(r["model"], tmp)
    model_sha = sha256_file(tmp)
    version = f"nvda-{model_sha[:12]}"
    mpath = models_dir / f"{version}.joblib"
    tmp.replace(mpath)
    data_sha = canonical_sha256(bars)
    manifest = {"model_path": str(mpath).replace("\\", "/"), "model_version": version, "model_sha256": model_sha,
                "model_family": r["family"], "trained_through": r["trained_through"],
                "data_sha256": data_sha, "dataset_dvc_md5": dvc_md5, "mlflow_run_id": None,
                "validation": {"holdout_start": r["holdout_start"], "n_holdout": r["n_holdout"],
                               "model": r["holdout_model"], "baseline": r["holdout_baseline"],
                               "brier_skill": r["brier_skill"], "cv_brier": r["cv_brier"]}}
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        mlflow.set_experiment("nvda")
        with mlflow.start_run() as run:
            mlflow.log_params({"model_family": r["family"], "n_train": r["n_train"], "n_holdout": r["n_holdout"],
                               "baseline_window": BASELINE_WINDOW, "seed": SEED})
            mlflow.set_tags({"data_sha256": data_sha, "dvc_md5": dvc_md5 or "", "trained_through": r["trained_through"],
                             "model_version": version, "model_sha256": model_sha, **(tags or {})})
            mlflow.log_metrics({**{f"holdout_{k}": v for k, v in r["holdout_model"].items()},
                                **{f"baseline_{k}": v for k, v in r["holdout_baseline"].items()},
                                "brier_skill": r["brier_skill"],
                                **{f"cv_brier_{k}": v for k, v in r["cv_brier"].items()}})
            mlflow.log_artifact(str(mpath))
            manifest["mlflow_run_id"] = run.info.run_id
    except Exception as e:  # noqa: BLE001
        manifest["mlflow_error"] = f"{type(e).__name__}: {e}"
    return manifest


def tag_run(run_id, **tags):
    if not run_id:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
        for k, v in tags.items():
            mlflow.tracking.MlflowClient().set_tag(run_id, k, str(v))
    except Exception:  # noqa: BLE001
        pass


def write_manifest(manifest, evidence):
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    tmp = evidence / "model_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, evidence / "model_manifest.json")


def train_and_register(bars, models_dir, evidence, dvc_md5=None, tags=None):
    """Fit, log to MLflow and write the serving manifest (initial deployment)."""
    r = fit_and_evaluate(bars)
    m = log_candidate(bars, r, models_dir, dvc_md5, tags)
    write_manifest(m, evidence)
    return r, m


def main():
    path = os.environ.get("DATASET_PATH", "data/nvda.csv")
    bars = load_bars(path)
    errs = validate_bars(bars)
    if errs:
        raise SystemExit(f"invalid dataset: {len(errs)} errors, first: {errs[0]}")
    _, m = train_and_register(bars, os.environ.get("MODELS_PATH", "models"), os.environ.get("EVIDENCE_PATH", "evidence"),
                              dvc_md5=hashlib.md5(Path(path).read_bytes()).hexdigest())
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
