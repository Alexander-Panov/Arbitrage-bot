"""
Backtest the NG arbitrage strategy on historical M1 data.

Usage:
    uv run python scripts/backtest.py [--start YYYY-MM-DD] [--end YYYY-MM-DD]
    uv run python scripts/backtest.py --start 2026-06-01 --end 2026-06-22 --json
    uv run python scripts/backtest.py --start 2026-06-01 --end 2026-06-22 --json signals.json

Defaults to the full available history.
"""

import argparse
import json
import math
import sys
from collections import deque
from datetime import date, timedelta, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

MOSCOW_TZ = timezone(timedelta(hours=3))

DATA_DIR = Path(__file__).parent.parent / "data" / "ng"
CONTRACTS_DIR = DATA_DIR / "contracts"
PAIRS_FILE = DATA_DIR / "ng_pairs_2026.json"

SPREAD_WINDOW = 25_000
WARMUP_MIN_POINTS = 30
Z_OPEN = 2.0
Z_CLOSE = 0.5
Z_STOP = 3.5
LOOKBACK_DAYS = 30
DEPOSIT = 1_000_000.0
COMM_RTSX = 0.00001
COMM_XNYM = 0.001

ROLL_DAYS_BEFORE = 5


def _load_contract(sym: str) -> pd.Series:
    path = CONTRACTS_DIR / f"{sym.replace('@', '_')}_m1.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(MOSCOW_TZ)
    df["minute"] = df["timestamp"].dt.floor("min")
    return df.groupby("minute")["close"].last()


def load_prices_by_calendar(
    pairs: list[dict],
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> tuple[pd.Series, pd.Series]:
    """Load RTSX/XNYM prices from per-contract CSVs using the active pair at each minute."""
    # Load only contracts relevant to the requested window
    cache: dict[str, pd.Series] = {}
    for pair in pairs:
        pair_end = pd.Timestamp(pair["end"], tz=MOSCOW_TZ)
        pair_start = pd.Timestamp(pair["start"], tz=MOSCOW_TZ)
        if pair_end < start or pair_start > end:
            continue
        for sym in (pair["rtsx"], pair["xnym"]):
            if sym not in cache:
                cache[sym] = _load_contract(sym)

    # Collect all minutes present in any of the loaded contracts
    all_minutes = sorted(
        {m for s in cache.values() for m in s.index if start - pd.Timedelta(days=LOOKBACK_DAYS) <= m <= end}
    )

    rtsx_vals, xnym_vals = {}, {}
    for minute in all_minutes:
        pair = active_pair_for(pairs, minute)
        if pair is None:
            continue
        rsym, xsym = pair["rtsx"], pair["xnym"]
        rs = cache.get(rsym)
        xs = cache.get(xsym)
        if rs is not None and minute in rs.index:
            rtsx_vals[minute] = rs[minute]
        if xs is not None and minute in xs.index:
            xnym_vals[minute] = xs[minute]

    return pd.Series(rtsx_vals, name="rtsx"), pd.Series(xnym_vals, name="xnym")


def _trading_days_until(target: date, from_date: date) -> int:
    if from_date >= target:
        return 0
    days, cur = 0, from_date
    while cur < target:
        if cur.weekday() < 5:
            days += 1
        cur += timedelta(days=1)
    return days


def active_pair_for(pairs: list[dict], dt: pd.Timestamp) -> Optional[dict]:
    today = dt.date()
    for i, p in enumerate(pairs):
        start = date.fromisoformat(p["start"])
        end = date.fromisoformat(p["end"])
        if today < start or today >= end:
            continue
        days_left = _trading_days_until(end, today)
        if days_left <= ROLL_DAYS_BEFORE and i + 1 < len(pairs):
            return pairs[i + 1]
        return p
    return None


def spread_stats(spreads: deque) -> tuple[float | None, float | None]:
    n = len(spreads)
    if n < WARMUP_MIN_POINTS:
        return None, None
    mu = sum(spreads) / n
    sigma = math.sqrt(sum((x - mu) ** 2 for x in spreads) / n)
    if sigma < 1e-9:
        return None, None
    return mu, sigma


def run_backtest(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    pairs = json.loads(PAIRS_FILE.read_text())

    rtsx_close, xnym_close = load_prices_by_calendar(pairs, start, end)

    merged = pd.concat({"rtsx": rtsx_close, "xnym": xnym_close}, axis=1, sort=True).dropna()
    merged.index = pd.to_datetime(merged.index).tz_localize(None).tz_localize(MOSCOW_TZ)

    seed_start = start - pd.Timedelta(days=LOOKBACK_DAYS)
    seed = merged[(merged.index >= seed_start) & (merged.index < start)]
    spreads: deque = deque(maxlen=SPREAD_WINDOW)
    for _, row in seed.iterrows():
        spreads.append(float(row["rtsx"]) - float(row["xnym"]))

    print(f"Seed: {len(spreads)} samples  ({seed_start.date()} → {start.date()})", file=sys.stderr)

    period = merged[(merged.index >= start) & (merged.index <= end)]
    print(f"Period samples: {len(period)}  ({start.date()} → {end.date()})\n", file=sys.stderr)

    position: dict | None = None
    trades: list[dict] = []

    for ts, row in period.iterrows():
        rtsx_px = float(row["rtsx"])
        xnym_px = float(row["xnym"])
        pair = active_pair_for(pairs, ts)
        rtsx_sym = pair["rtsx"] if pair else "UNKNOWN@RTSX"
        xnym_sym = pair["xnym"] if pair else "UNKNOWN@XNYM"
        spread = rtsx_px - xnym_px
        spreads.append(spread)

        mu, sigma = spread_stats(spreads)
        if mu is None:
            continue

        z = (spread - mu) / sigma

        if position is not None:
            if abs(z) < Z_CLOSE or abs(z) > Z_STOP:
                reason = "CONVERGE" if abs(z) < Z_CLOSE else "STOPLOSS"
                exit_comm = (
                    rtsx_px * position["qty"] * COMM_RTSX
                    + xnym_px * position["qty"] * COMM_XNYM
                )
                gross = (spread - position["entry_spread"]) * position["dir"] * position["qty"]
                net = gross - position["entry_comm"] - exit_comm
                trades.append({
                    "type": "CLOSE",
                    "reason": reason,
                    "time": ts,
                    "rtsx_sym": position["rtsx_sym"],
                    "xnym_sym": position["xnym_sym"],
                    "rtsx_px": rtsx_px,
                    "xnym_px": xnym_px,
                    "spread": spread,
                    "z": z,
                    "gross": gross,
                    "net": net,
                    "entry_time": position["entry_time"],
                    "dir": "LONG" if position["dir"] == 1 else "SHORT",
                    "qty": position["qty"],
                })
                position = None
        else:
            if abs(z) > Z_OPEN:
                qty = max(1, int(DEPOSIT / (rtsx_px * (1 + COMM_RTSX) + xnym_px * (1 + COMM_XNYM))))
                dir_ = 1 if z < 0 else -1
                entry_comm = rtsx_px * qty * COMM_RTSX + xnym_px * qty * COMM_XNYM
                position = {
                    "dir": dir_,
                    "qty": qty,
                    "rtsx_sym": rtsx_sym,
                    "xnym_sym": xnym_sym,
                    "entry_rtsx": rtsx_px,
                    "entry_xnym": xnym_px,
                    "entry_spread": spread,
                    "entry_time": ts,
                    "entry_comm": entry_comm,
                    "min_capital": (rtsx_px + xnym_px) * qty,
                }
                trades.append({
                    "type": "OPEN",
                    "dir": "LONG_SPREAD" if dir_ == 1 else "SHORT_SPREAD",
                    "time": ts,
                    "rtsx_sym": rtsx_sym,
                    "xnym_sym": xnym_sym,
                    "rtsx_px": rtsx_px,
                    "xnym_px": xnym_px,
                    "spread": spread,
                    "z": z,
                    "qty": qty,
                })

    return trades, period, position


def print_table(trades: list[dict], period: pd.DataFrame, open_position: dict | None) -> None:
    col = 100
    print("=" * col)
    print(f"{'#':>3}  {'TYPE':<6}  {'DIR / REASON':<14}  {'TIME (MSK)':>22}  "
          f"{'RTSX':>8}  {'XNYM':>8}  {'SPREAD':>8}  {'Z':>7}  {'NET P&L':>10}")
    print("-" * col)

    trade_num = 0
    total_pnl = 0.0

    for t in trades:
        if t["type"] == "OPEN":
            trade_num += 1
            print(
                f"{trade_num:>3}  OPEN   {t['dir']:<14}  {str(t['time'])[:22]:>22}  "
                f"{t['rtsx_px']:>8.4f}  {t['xnym_px']:>8.4f}  {t['spread']:>8.4f}  "
                f"{t['z']:>+7.3f}  {'—':>10}  qty={t['qty']}"
            )
        else:
            total_pnl += t["net"]
            held = t["time"] - t["entry_time"]
            print(
                f"     CLOSE  {t['reason']:<14}  {str(t['time'])[:22]:>22}  "
                f"{t['rtsx_px']:>8.4f}  {t['xnym_px']:>8.4f}  {t['spread']:>8.4f}  "
                f"{t['z']:>+7.3f}  {t['net']:>+10.4f}  "
                f"held={str(held).split('.')[0]}  ({t['dir']})"
            )

    if open_position is not None:
        last_row = period.iloc[-1]
        last_rtsx = float(last_row["rtsx"])
        last_xnym = float(last_row["xnym"])
        upnl = (
            (last_rtsx - last_xnym - open_position["entry_spread"])
            * open_position["dir"]
            * open_position["qty"]
        )
        dir_label = "LONG_SPREAD" if open_position["dir"] == 1 else "SHORT_SPREAD"
        print(
            f"\n*** OPEN at period end: {dir_label}  qty={open_position['qty']}"
            f"  entry={open_position['entry_time']}  unrealized={upnl:+.4f}"
        )

    closed = [t for t in trades if t["type"] == "CLOSE"]
    wins = sum(1 for t in closed if t["net"] > 0)
    losses = sum(1 for t in closed if t["net"] <= 0)

    print("-" * col)
    print(f"Trades closed : {len(closed)}  (W{wins} / L{losses})")
    print(f"Total net P&L : {total_pnl:+.4f}")
    if open_position:
        print("Open position : YES (unrealized not included above)")


def trades_to_signals(trades: list[dict]) -> list[dict]:
    """Convert backtest trades to Arena order signals (two orders per trade leg)."""
    signals = []
    for t in trades:
        if t["type"] == "OPEN":
            if t["dir"] == "LONG_SPREAD":
                rtsx_side, xnym_side = "SIDE_BUY", "SIDE_SELL"
            else:
                rtsx_side, xnym_side = "SIDE_SELL", "SIDE_BUY"
        else:
            if t["dir"] == "LONG":
                rtsx_side, xnym_side = "SIDE_SELL", "SIDE_BUY"
            else:
                rtsx_side, xnym_side = "SIDE_BUY", "SIDE_SELL"

        ts = t["time"].isoformat()
        qty = str(t["qty"])
        signals.append({"timestamp": ts, "symbol": t["rtsx_sym"], "quantity": qty, "side": rtsx_side})
        signals.append({"timestamp": ts, "symbol": t["xnym_sym"], "quantity": qty, "side": xnym_side})

    return signals


def main() -> None:
    parser = argparse.ArgumentParser(description="NG arbitrage backtest")
    parser.add_argument("--start", default=None, help="Start date YYYY-MM-DD (default: first bar)")
    parser.add_argument("--end",   default=None, help="End date   YYYY-MM-DD (default: last bar)")
    parser.add_argument(
        "--json", nargs="?", const="-", metavar="FILE",
        help="Output signals as JSON. Optionally specify a file path; omit to print to stdout.",
    )
    args = parser.parse_args()

    pairs = json.loads(PAIRS_FILE.read_text())
    first_bar = pd.Timestamp(pairs[0]["start"], tz=MOSCOW_TZ)
    last_bar  = pd.Timestamp(pairs[-1]["end"],  tz=MOSCOW_TZ)

    start = pd.Timestamp(args.start, tz=MOSCOW_TZ) if args.start else first_bar
    end   = pd.Timestamp(args.end,   tz=MOSCOW_TZ) if args.end   else last_bar

    trades, period, open_position = run_backtest(start, end)

    if args.json is None:
        print_table(trades, period, open_position)
    else:
        print_table(trades, period, open_position)
        signals = trades_to_signals(trades)
        output = json.dumps(signals, ensure_ascii=False, indent=2)
        if args.json == "-":
            print(output)
        else:
            Path(args.json).write_text(output, encoding="utf-8")
            print(f"Saved {len(signals)} signals → {args.json}", file=sys.stderr)


if __name__ == "__main__":
    main()