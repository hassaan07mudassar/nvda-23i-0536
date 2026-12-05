from src.data.prep import load_bars
from src.data.validation import canonical_sha256, validate_bars

OK = {"date": "2025-03-06", "open": 120.0, "high": 124.0, "low": 119.0, "close": 123.0, "volume": 10}


def codes(bars):
    return {e["code"] for e in validate_bars(bars)}


def test_valid():
    assert validate_bars([OK, {**OK, "date": "2025-03-07"}]) == []


def test_bad_rows():
    assert "DUPLICATE_DATE" in codes([OK, OK])
    assert "NOT_ASCENDING" in codes([{**OK, "date": "2025-03-07"}, OK])
    assert "BAD_DATE" in codes([{**OK, "date": "2025-3-6"}])
    assert "BAD_PRICE" in codes([{**OK, "close": None}])
    assert "BAD_PRICE" in codes([{**OK, "open": float("nan")}])
    assert "BAD_OHLC" in codes([{**OK, "close": 130.0}])
    assert "BAD_VOLUME" in codes([{**OK, "volume": -1}])
    assert "BAD_VOLUME" in codes([{**OK, "volume": 1.5}])
    assert validate_bars([{**OK, "volume": 0}]) == []


def test_hash_order_independent():
    a, b = OK, {**OK, "date": "2025-03-07"}
    assert canonical_sha256([b, a]) == canonical_sha256([a, b])


def test_loader_accepts_six_column(tmp_path):
    p = tmp_path / "n.csv"
    p.write_text("date,open,high,low,close,volume\n2025-03-06,120,124,119,123,10\n")
    assert load_bars(p) == [{**OK}]
