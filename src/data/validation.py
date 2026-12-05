import hashlib
import json
import math
import re
from datetime import date

COLUMNS = ["date", "open", "high", "low", "close", "volume"]
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate_bars(bars):
    """Return a list of {index, date, field, code, message}; empty means valid. Never repairs rows."""
    errs = []

    def err(i, field, code, msg):
        errs.append({"index": i, "date": bars[i].get("date") if isinstance(bars[i], dict) else None,
                     "field": field, "code": code, "message": msg})

    prev = None
    for i, b in enumerate(bars):
        if not isinstance(b, dict):
            err(i, None, "NOT_OBJECT", "bar is not an object")
            continue
        d = b.get("date")
        ok_date = False
        if isinstance(d, str) and _ISO.match(d):
            try:
                date.fromisoformat(d)
                ok_date = True
            except ValueError:
                pass
        if not ok_date:
            err(i, "date", "BAD_DATE", f"invalid ISO date: {d!r}")
        elif prev is not None:
            if d == prev:
                err(i, "date", "DUPLICATE_DATE", f"duplicate date {d}")
            elif d < prev:
                err(i, "date", "NOT_ASCENDING", f"{d} follows {prev}")
        if ok_date:
            prev = d

        px_ok = True
        for f in ("open", "high", "low", "close"):
            v = b.get(f)
            if not _num(v) or v <= 0:
                err(i, f, "BAD_PRICE", f"{f} must be finite and positive: {v!r}")
                px_ok = False
        if px_ok:
            o, h, l, c = b["open"], b["high"], b["low"], b["close"]
            if not (l <= o <= h and l <= c <= h and l <= h):
                err(i, None, "BAD_OHLC", f"need low<=open,close<=high: o={o} h={h} l={l} c={c}")

        v = b.get("volume")
        if not _num(v) or v < 0 or v != int(v):
            err(i, "volume", "BAD_VOLUME", f"volume must be a nonnegative integer: {v!r}")
    return errs


def canonical_sha256(bars):
    """SHA-256 of the canonical JSON of bars (stable sort by date), per the contract."""
    s = json.dumps(sorted(bars, key=lambda b: b["date"]), sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
