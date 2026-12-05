import csv
import sys
from pathlib import Path

from src.data.validation import COLUMNS, canonical_sha256, validate_bars


def _cell(col, s):
    s = (s or "").strip()
    if s == "":
        return None
    try:
        x = float(s)
    except ValueError:
        return s if col == "date" else None  # unparseable number stays invalid, never imputed
    if col == "volume" and x.is_integer():
        return int(x)
    return x


def load_bars(path, symbol="NVDA"):
    """Load a 6-column nvda.csv, or a multi-ticker file with a Name column (filtered to symbol).
    Returns bars sorted by date; values are not repaired."""
    with open(path, newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        missing = [c for c in COLUMNS if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing columns {missing}")
        has_name = "Name" in rd.fieldnames
        bars = [{c: _cell(c, r[c]) if c != "date" else r[c].strip() for c in COLUMNS}
                for r in rd if not has_name or r["Name"] == symbol]
    return sorted(bars, key=lambda b: b["date"])


def write_csv(bars, out):
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(bars)


if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    bars = load_bars(src)
    errs = validate_bars(bars)
    if errs:
        sys.exit(f"validation failed: {len(errs)} errors, first: {errs[0]}")
    write_csv(bars, out)
    print(f"rows={len(bars)} range={bars[0]['date']}..{bars[-1]['date']} sha256={canonical_sha256(bars)}")
