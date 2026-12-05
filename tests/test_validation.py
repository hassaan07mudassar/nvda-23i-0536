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


def test_more_invalid_cases():
    nan, inf = float("nan"), float("inf")
    for field, bad, code in [("open", nan, "BAD_PRICE"), ("high", inf, "BAD_PRICE"), ("low", 0, "BAD_PRICE"),
                             ("close", -1.0, "BAD_PRICE"), ("close", "123", "BAD_PRICE"), ("volume", True, "BAD_VOLUME"),
                             ("volume", None, "BAD_VOLUME"), ("volume", nan, "BAD_VOLUME"), ("date", None, "BAD_DATE"),
                             ("date", "2025-02-30", "BAD_DATE"), ("date", "20250306", "BAD_DATE")]:
        assert code in codes([{**OK, field: bad}]), (field, bad)
    assert "BAD_VOLUME" in codes([{k: v for k, v in OK.items() if k != "volume"}])
    assert "BAD_OHLC" in codes([{**OK, "open": 130.0}])   # open above high
    assert "BAD_OHLC" in codes([{**OK, "low": 121.0}])    # low above open
    assert {"NOT_ASCENDING", "DUPLICATE_DATE"} <= codes([{**OK, "date": "2025-03-08"}, OK, OK])
    assert validate_bars([{**OK, "volume": 5.0}]) == []   # integral float is still a whole number of shares
    errs = validate_bars([OK, {**OK, "date": "2025-03-07", "close": None}])
    assert errs[0]["index"] == 1 and errs[0]["field"] == "close" and errs[0]["date"] == "2025-03-07"  # structured error


def test_validation_never_mutates_or_imputes():
    bars = [{**OK, "close": None}, {**OK, "date": "2025-03-07"}]
    snap = [dict(b) for b in bars]
    validate_bars(bars)
    assert bars == snap


def test_canonical_hash_matches_reference_and_literal():
    import hashlib
    import json

    a, b = {**OK, "date": "2025-03-07", "volume": 230000000}, OK
    ref = hashlib.sha256(json.dumps(sorted([a, b], key=lambda x: x["date"]), sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()
    assert canonical_sha256([a, b]) == canonical_sha256([b, a]) == ref
    assert canonical_sha256([dict(reversed(list(b.items()))), a]) == ref  # key order irrelevant
    assert len(ref) == 64 and ref == ref.lower()
    # duplicate dates: stable sort keeps received order, so the two orders differ
    d1, d2 = {**OK, "close": 121.0}, {**OK, "close": 122.0}
    assert canonical_sha256([d1, d2]) != canonical_sha256([d2, d1])
    with pytest.raises(ValueError):
        canonical_sha256([{**OK, "close": float("nan")}])


import pytest  # noqa: E402
