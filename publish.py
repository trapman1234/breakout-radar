"""Run by GitHub: scan the stocks and write data.json for the web app."""
import json, sys
import screener

screener.scan()
s = screener.state
total = len((screener.HERE / "tickers.txt").read_text().split())
loaded = int(s["status"].split()[2]) if s["status"].startswith("Done") else 0
if loaded < total / 2:       # keep yesterday's list online rather than publish a broken one
    sys.exit(f"Not publishing. {s['status']}")
(screener.HERE / "data.json").write_text(
    json.dumps({k: s[k] for k in ("rows", "asof", "status")}, allow_nan=False))
print(s["status"], len(s["rows"]), "setups")
