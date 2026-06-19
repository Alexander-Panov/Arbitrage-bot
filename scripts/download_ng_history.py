"""
Download M1 historical data for NG futures arbitrage pairs (RTSX vs XNYM) for 2026.
Saves per-contract CSVs and stitched continuous series per exchange.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from finam_trade_api import FinamClient
from finam_trade_api.market_data import BarsRequest, TimeFrame

BASE_DIR = Path(__file__).parent.parent
load_dotenv(BASE_DIR / ".env")

MOSCOW_TZ = timezone(timedelta(hours=3))
PAIRS_FILE = BASE_DIR / "data" / "ng" / "ng_pairs_2026.json"
CONTRACTS_DIR = BASE_DIR / "data" / "ng" / "contracts"
OUTPUT_DIR = BASE_DIR / "data" / "ng"

M1_CHUNK_DAYS = 6  # safe under the 7-day API limit per M1 request
RATE_LIMIT_SLEEP = 0.35  # seconds between requests (~170 req/min)


def fetch_m1(client: FinamClient, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    all_rows = []
    cursor = start
    while cursor < end:
        chunk_end = min(cursor + timedelta(days=M1_CHUNK_DAYS), end)
        req = BarsRequest(symbol=symbol, timeframe=TimeFrame.TIME_FRAME_M1)
        req.interval.start_time.FromDatetime(cursor)
        req.interval.end_time.FromDatetime(chunk_end)
        try:
            bars = list(client.market_data.Bars(req).bars)
        except Exception as e:
            print(f"    ERROR {symbol} {cursor.date()}–{chunk_end.date()}: {e}")
            bars = []

        if bars:
            all_rows.extend({
                "timestamp": b.timestamp.ToDatetime(tzinfo=timezone.utc).astimezone(MOSCOW_TZ),
                "open":   float(b.open.value),
                "high":   float(b.high.value),
                "low":    float(b.low.value),
                "close":  float(b.close.value),
                "volume": float(b.volume.value),
            } for b in bars)
            print(f"    {symbol}: {cursor.date()}–{chunk_end.date()} → {len(bars)} bars")
        else:
            print(f"    {symbol}: {cursor.date()}–{chunk_end.date()} → 0 bars")

        cursor = chunk_end
        time.sleep(RATE_LIMIT_SLEEP)

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    return df


def load_or_fetch(client: FinamClient, symbol: str, start: datetime, end: datetime) -> pd.DataFrame:
    path = CONTRACTS_DIR / f"{symbol.replace('@', '_')}_m1.csv"

    if path.exists():
        existing = pd.read_csv(path, parse_dates=["timestamp"])
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], utc=True).dt.tz_convert(MOSCOW_TZ)
        last_ts = existing["timestamp"].max().to_pydatetime()
        if last_ts >= end - timedelta(minutes=1):
            print(f"  {symbol}: up to date ({last_ts:%Y-%m-%d %H:%M %Z})")
            return existing
        fetch_start = last_ts + timedelta(minutes=1)
        print(f"  {symbol}: updating {fetch_start:%Y-%m-%d %H:%M} → {end:%Y-%m-%d %H:%M} ...")
        new_df = fetch_m1(client, symbol, fetch_start, end)
        if new_df.empty:
            return existing
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        combined.to_csv(path, index=False)
        print(f"  Appended {len(new_df):,} rows → {path.name}  (total: {len(combined):,})")
        return combined

    print(f"  Fetching {symbol} from scratch ...")
    df = fetch_m1(client, start, end)
    if not df.empty:
        df.to_csv(path, index=False)
        print(f"  Saved {len(df):,} rows → {path.name}")
    return df


def refresh_history() -> None:
    """Download missing M1 bars for all active pairs. Safe to call on every startup."""
    CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)

    pairs = json.loads(PAIRS_FILE.read_text())
    today = datetime.now(MOSCOW_TZ)

    with FinamClient(secret=os.environ["FINAM_API_KEY"]) as client:
        for pair in pairs:
            month = pair["month"]
            rtsx_sym = pair["rtsx"]
            xnym_sym = pair["xnym"]
            start = datetime.fromisoformat(pair["start"]).replace(tzinfo=MOSCOW_TZ)
            end = min(datetime.fromisoformat(pair["end"]).replace(tzinfo=MOSCOW_TZ), today)

            if start >= today:
                continue

            print(f"\n[{month}] {rtsx_sym} ↔ {xnym_sym}")
            load_or_fetch(client, rtsx_sym, start, end)
            load_or_fetch(client, xnym_sym, start, end)


def main():
    refresh_history()

    # Rebuild stitched continuous CSVs from updated contract files
    pairs = json.loads(PAIRS_FILE.read_text())
    rtsx_parts, xnym_parts = [], []
    for pair in pairs:
        for sym, parts in [(pair["rtsx"], rtsx_parts), (pair["xnym"], xnym_parts)]:
            path = CONTRACTS_DIR / f"{sym.replace('@', '_')}_m1.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path, parse_dates=["timestamp"])
            if not df.empty:
                df["contract"] = sym
                parts.append(df)

    for name, parts in [("rtsx", rtsx_parts), ("xnym", xnym_parts)]:
        if not parts:
            continue
        series = pd.concat(parts, ignore_index=True)
        series = series.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
        out = OUTPUT_DIR / f"ng_{name}_m1_continuous.csv"
        series.to_csv(out, index=False)
        print(f"\nNG {name.upper()} continuous: {len(series):,} bars → {out.name}")


if __name__ == "__main__":
    main()