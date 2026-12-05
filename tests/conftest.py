import os
import tempfile
import warnings

import pytest

warnings.filterwarnings("ignore")
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
os.environ["MLFLOW_TRACKING_URI"] = "sqlite:///" + tempfile.mkdtemp().replace("\\", "/") + "/mlflow.db"


@pytest.fixture(scope="session", autouse=True)
def fast_models():
    """Tests use the logistic-regression candidate only; model selection itself is not under test here."""
    import src.ml.train as T

    orig = T.candidates
    T.candidates = lambda: {"logreg": orig()["logreg"]}
    yield
    T.candidates = orig
