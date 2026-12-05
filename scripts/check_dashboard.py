"""Run every Grafana panel query over the last 30 minutes and record whether it returned live data."""
import json
import time
import urllib.parse

from common import PROM, ROOT, get

dash = json.loads((ROOT / "monitoring/grafana/dashboards/nvda.json").read_text(encoding="utf-8"))
now = time.time()
rows, empty = [], 0
for p in dash["panels"]:
    for t in p["targets"]:
        q = urllib.parse.urlencode({"query": t["expr"], "start": now - 1800, "end": now, "step": 15})
        res = json.loads(get(f"{PROM}/api/v1/query_range?{q}"))["data"]["result"]
        pts = sum(len(s["values"]) for s in res)
        varied = any(len({v[1] for v in s["values"]}) > 1 for s in res)
        empty += not res
        rows.append({"panel": p["title"], "expr": t["expr"], "series": len(res), "points": pts, "values_change": varied})
        print(f"{'OK ' if res else 'EMPTY'} {p['title']}: {len(res)} series, {pts} points")
(ROOT / "evidence/grafana_panels.json").write_text(json.dumps({"checked_at": now, "empty_queries": empty, "queries": rows}, indent=1), encoding="utf-8")
