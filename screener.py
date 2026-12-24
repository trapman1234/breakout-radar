"""Breakout Radar: finds chart-pattern setups."""
import json
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd

HERE = Path(__file__).parent
# Settings per timeframe: trend average, base length/width, flag pole gain, cup length,
# and how many bars a past breakout had to reach its target.
TF = {"Daily":   dict(rule=None,    ma=50, base=25, width=.15, pole=.15, cup=130, swing=60, hold=40),
      "Weekly":  dict(rule="W-FRI", ma=30, base=12, width=.22, pole=.30, cup=40,  swing=36, hold=26),
      "Monthly": dict(rule="ME",    ma=10, base=8,  width=.35, pole=.50, cup=24,  swing=24, hold=12)}

def resample(d, rule, cutoff):
    """Build weekly/monthly bars and drop any bar whose period has not finished."""
    if rule:
        d = d.resample(rule).agg({"open": "first", "high": "max", "low": "min",
                                  "close": "last", "volume": "sum"}).dropna()
    return d[d.index <= cutoff]

def shapes(d, i, c):
    """Patterns whose shape is complete at bar i: [(name, buy level, stop level)]."""
    h, l, cl = d.high.values, d.low.values, d.close.values
    found = []
    ma = d.close.values[i - c["ma"] + 1:i + 1].mean()
    before = d.close.values[i - c["ma"] - 3:i - 3].mean()
    if not (cl[i] > ma > before):                     # uptrend required
        return found
    n = c["base"]                                     # flat base
    top, low = h[i - n + 1:i + 1].max(), l[i - n + 1:i + 1].min()
    if (top - low) / top <= c["width"]:
        found.append(("Flat base", top, l[i - 7:i + 1].min()))
    for f in range(3, 9):                             # bull flag of f bars after a sharp run
        s = i - f + 1
        top, start = h[s - 5:s].max(), l[s - 15:s].min()
        low = l[s:i + 1].min()
        if top / start - 1 >= c["pole"] and h[s:i + 1].max() <= top and top - low <= .5 * (top - start):
            found.append(("Bull flag", top, low))
            break
    n = c["cup"]                                      # cup with handle
    if i >= n:
        k = max(4, n // 12)                           # handle length
        cup = h[i - n + 1:i - k + 1]
        r = int(np.argmax(cup[:len(cup) // 2]))
        rim = cup[r]
        bottom = l[i - n + 1 + r:i - k + 1].min()
        depth = (rim - bottom) / rim
        right = h[i - n // 5:i + 1].max()
        handle = l[i - k + 1:i + 1].min()
        if (.12 <= depth <= .45 and rim * .93 <= right <= rim * 1.05
                and handle >= bottom + .6 * (rim - bottom)):
            found.append(("Cup with handle", h[i - k + 1:i + 1].max(), handle))
    w = c["swing"]
    if i >= w:
        found += swing_shapes(h[i - w + 1:i + 1], l[i - w + 1:i + 1], cl[i], c["width"])
    n = 20                                            # pullback to the rising 20-bar average
    if i >= n + 5:
        avg, earlier = cl[i - n + 1:i + 1].mean(), cl[i - n - 4:i - 4].mean()
        if (avg > earlier and l[i - 2:i + 1].min() <= avg * 1.01 and cl[i] >= avg
                and h[i - 15:i - 2].max() >= avg * (1 + c["width"] / 3)):
            found.append(("Pullback to average", h[i], l[i - 2:i + 1].min()))
    return found

def swing_shapes(h, l, close, width):
    """Patterns built from highs and lows across one window."""
    found, w, tol = [], len(h), width / 5
    t = w // 3
    highs = [h[:t].max(), h[t:2 * t].max(), h[2 * t:].max()]
    lows = [l[:t].min(), l[t:2 * t].min(), l[2 * t:].min()]
    top = max(highs)

    # Ascending triangle: flat ceiling, each low higher than the last.
    if (min(highs) >= top * (1 - tol) and lows[1] >= lows[0] * (1 + tol / 2)
            and lows[2] >= lows[1] * (1 + tol / 2)):
        found.append(("Ascending triangle", top, lows[2]))

    # Tightening range: each third swings much less than the one before.
    size = [(a - b) / a for a, b in zip(highs, lows)]
    if size[1] <= .7 * size[0] and size[2] <= .7 * size[1] and highs[2] >= top * .9:
        found.append(("Tightening range", highs[2], lows[2]))

    # Double bottom: two similar lows with a clear bounce between; buy above that bounce.
    a, b = int(np.argmin(l[:w // 2])), w // 2 + int(np.argmin(l[w // 2:]))
    if b - a >= w // 4 and b <= w - 4 and abs(l[b] / l[a] - 1) <= tol:
        neck = h[a:b + 1].max()
        if neck / min(l[a], l[b]) - 1 >= width * .6 and (neck + l[b]) / 2 <= close:
            found.append(("Double bottom", neck, l[b:].min()))

    # Inverse head and shoulders: a low, a deeper low, then a higher low.
    head = t + int(np.argmin(l[t:2 * t]))
    left, right = int(np.argmin(l[:t])), 2 * t + int(np.argmin(l[2 * t:]))
    if (l[head] <= min(l[left], l[right]) * (1 - tol) and abs(l[right] / l[left] - 1) <= 2 * tol
            and right <= w - 3):
        neck = max(h[left:head].max(), h[head + 1:right + 1].max())
        if (neck + l[right]) / 2 <= close:
            found.append(("Inverse head and shoulders", neck, l[right:].min()))
    return found

def analyze(d, c):
    """Current setups for one stock, and the outcome of every past breakout."""
    start = c["ma"] + 20
    if len(d) <= start + 1:
        return [], []
    vol, avg = d.volume.values, d.volume.shift().rolling(20).mean().values
    cl, h, l = d.close.values, d.high.values, d.low.values
    past, busy, prior = [], {}, []
    for i in range(start, len(d)):
        for name, level, stop in prior:               # did bar i break out of yesterday's shape?
            if cl[i] > level and vol[i] >= 1.4 * avg[i] and i > busy.get(name, 0):
                entry = cl[i]
                stop = max(stop, entry * (1 - 1.5 * c["width"]))
                target, result, end = entry + 2 * (entry - stop), None, i + c["hold"]
                for j in range(i + 1, min(end + 1, len(d))):
                    if l[j] <= stop:                  # both in one bar counts as a loss
                        result = min(-1.0, (d.open.values[j] - entry) / (entry - stop)); break
                    if h[j] >= target:
                        result = 2.0; break
                if result is None and end < len(d):
                    result = (cl[end] - entry) / (entry - stop)
                if result is not None:
                    past.append((name, result))
                busy[name] = end
        now = shapes(d, i, c)
        if i == len(d) - 1:
            break
        prior = now
    i = len(d) - 1
    ratio = vol[i] / avg[i] if avg[i] > 0 else 0
    current = []
    for name, level, stop in prior:
        if cl[i] > level and ratio >= 1.4:
            current.append(dict(pattern=name, status="Breaking out", level=level, stop=stop, vol=ratio))
    have = {x["pattern"] for x in current}
    for name, level, stop in now:
        if name not in have and level * .95 <= cl[i] <= level:
            current.append(dict(pattern=name, status="Setting up", level=level, stop=stop, vol=ratio))
    return current, past

def gains(d):
    c = d.close
    g = lambda n: round((c.iloc[-1] / c.iloc[-1 - n] - 1) * 100, 1) if len(c) > n else None
    return dict(day=g(1), week=g(5), month=g(21), year=g(252))

def spike(d):
    """A daily move at least twice the usual size, on at least 1.5x usual volume."""
    move = d.close.pct_change() * 100
    usual = move.abs().iloc[-21:-1].mean()
    rv = d.volume.iloc[-1] / d.volume.iloc[-21:-1].mean()
    m = move.iloc[-1]
    if abs(m) >= max(3, 2 * usual) and rv >= 1.5:
        return f"{'UP' if m > 0 else 'DOWN'} {m:+.1f}% on {rv:.1f}x volume"
    return ""

def cap_group(cap):
    if not cap: return "n/a"
    for name, floor in (("Mega", 200e9), ("Large", 10e9), ("Mid", 2e9), ("Small", 300e6)):
        if cap >= floor: return name
    return "Micro"

def build(prices, cutoff, info):
    """prices: {ticker: daily DataFrame}. info(ticker) -> (float shares, market cap)."""
    rows, history = [], {}
    for sym, daily in prices.items():
        daily = daily[daily.index <= cutoff]
        if len(daily) < 100 or daily.index[-1] < cutoff - timedelta(days=7):
            continue
        price, found = daily.close.iloc[-1], []
        for tf, c in TF.items():
            current, past = analyze(resample(daily, c["rule"], cutoff), c)
            for name, result in past:
                history.setdefault((tf, name), []).append(result)
            for x in current:
                x["stop"] = max(x["stop"], x["level"] * (1 - 1.5 * c["width"]))  # same cap as history
                if not x["stop"] < price <= x["level"] * 1.05:
                    continue                          # already failed, or run too far to chase
                if x["status"] == "Setting up" and price > x["level"]:
                    x["status"] = "Above level, unconfirmed"
                found.append(dict(x, timeframe=tf))
        if not found:
            continue
        flt, cap = info(sym)
        base = dict(ticker=sym, price=round(float(price), 2), **gains(daily), float=flt,
                    cap=cap_group(cap), volume=int(daily.volume.iloc[-1]), spike=spike(daily))
        for x in found:
            rows.append(dict(base, timeframe=x["timeframe"], pattern=x["pattern"], status=x["status"],
                             level=round(float(x["level"]), 2), stop=round(float(x["stop"]), 2),
                             volratio=round(float(x["vol"]), 1),
                             target=round(float(x["level"] + 2 * (x["level"] - x["stop"])), 2),
                             gain=round(float(200 * (x["level"] - x["stop"]) / x["level"]), 1)))
    for row in rows:
        r = history.get((row["timeframe"], row["pattern"]), [])
        row["n"] = len(r)
        row["winrate"] = round(100 * sum(v == 2.0 for v in r) / len(r)) if len(r) >= 20 else None
        row["avgr"] = round(float(np.mean(r)), 2) if len(r) >= 20 else None
    return rows

# ---------------- data and web page ----------------
state = dict(rows=[], status="Starting...", asof="", busy=False)

def scan():
    state.update(busy=True, status="Downloading prices...")
    try:
        import yfinance as yf
        symbols = (HERE / "tickers.txt").read_text().upper().split()
        raw = yf.download(symbols, period="10y", auto_adjust=True, group_by="ticker", progress=False)
        prices = {}
        for s in symbols:
            try:
                d = raw[s].rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna()
                d.index = d.index.tz_localize(None)
                if len(d): prices[s] = d
            except KeyError:
                pass
        if not prices:
            raise RuntimeError("no price data came back; wait a few minutes and try again")
        now = datetime.now(ZoneInfo("America/New_York"))
        day = now.date() if (now.hour, now.minute) >= (16, 15) else now.date() - timedelta(days=1)
        cutoff = pd.Timestamp(day)

        def info(sym):
            state["status"] = f"Checking float and size: {sym}"
            try:
                i = yf.Ticker(sym).info
                return i.get("floatShares"), i.get("marketCap")
            except Exception:
                return None, None

        state["status"] = "Looking for patterns (a few minutes)..."
        rows = build(prices, cutoff, info)
        state.update(rows=rows, asof=str(max(d[d.index <= cutoff].index[-1] for d in prices.values()).date()),
                     status=f"Done. Loaded {len(prices)} of {len(symbols)} tickers.")
    except Exception as e:
        state["status"] = f"Scan failed: {e}"
    state["busy"] = False
