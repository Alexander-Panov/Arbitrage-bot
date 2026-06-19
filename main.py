"""
Natural Gas Futures Arbitrage: RTSX vs XNYM
Mean-reversion z-score strategy with automatic monthly rollover.
"""

import asyncio
import json
import logging
import math
import os
import signal
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import grpc
import pandas as pd
from dotenv import load_dotenv
from finam_trade_api import AsyncFinamClient
from finam_trade_api.market_data import SubscribeQuoteRequest

from arena import SIDE_BUY, SIDE_SELL, ArenaClient, OrderResult
from scripts.download_ng_history import refresh_history

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data" / "ng"
PAIRS_FILE = DATA_DIR / "ng_pairs_2026.json"
CONTRACTS_DIR = DATA_DIR / "contracts"

# ── Strategy parameters ────────────────────────────────────────────────────
DEPOSIT = 1_000_000.0       # RUB (normalized units)
Z_OPEN = 2.0                # open position threshold
Z_CLOSE = 0.5               # convergence close threshold
Z_STOP = 3.5                # stop-loss threshold
LOOKBACK_DAYS = 30          # days of history to seed the rolling window
SPREAD_WINDOW = 25_000      # max in-memory spread samples in deque (~30 days of M1)
SAMPLE_SEC = 5              # throttle: min seconds between signal evaluations
STALE_QUOTE_SEC = 30        # max age of a quote before considered stale
WARMUP_MIN_POINTS = 30      # min samples required before trading
ROLL_DAYS_BEFORE = 5        # trading days before expiry to roll contract
COMM_RTSX = 0.00001         # 0.001% per order value
COMM_XNYM = 0.001           # 0.1% per order value
RECONNECT_DELAY = 5         # seconds between reconnect attempts
STATUS_INTERVAL = 60        # seconds between open-position status prints

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("ng_arb")


# ── Rollover / calendar ────────────────────────────────────────────────────

def _trading_days_until(target: date) -> int:
    today = date.today()
    if today >= target:
        return 0
    days, cur = 0, today
    while cur < target:
        if cur.weekday() < 5:
            days += 1
        cur += timedelta(days=1)
    return days


def load_pairs() -> list[dict]:
    return json.loads(PAIRS_FILE.read_text())


def active_pair(pairs: list[dict]) -> Optional[dict]:
    """Return active contract pair, rolling ROLL_DAYS_BEFORE trading days early."""
    today = date.today()
    for i, p in enumerate(pairs):
        start = date.fromisoformat(p["start"])
        end = date.fromisoformat(p["end"])
        if today < start or today >= end:
            continue
        days_left = _trading_days_until(end)
        if days_left <= ROLL_DAYS_BEFORE and i + 1 < len(pairs):
            nxt = pairs[i + 1]
            log.info(f"ROLLOVER  {p['rtsx']} → {nxt['rtsx']}  ({days_left} trading days to expiry)")
            return nxt
        return p
    return None


# ── Rolling spread window ──────────────────────────────────────────────────

def _spread_stats(spreads: deque) -> tuple[Optional[float], Optional[float]]:
    """Mean and std from rolling deque (population std, no ddof)."""
    n = len(spreads)
    if n < WARMUP_MIN_POINTS:
        return None, None
    mu = sum(spreads) / n
    sigma = math.sqrt(sum((x - mu) ** 2 for x in spreads) / n)
    if sigma < 1e-9:
        return None, None
    return mu, sigma


def _load_contract_series(sym: str, cutoff: pd.Timestamp) -> pd.Series:
    path = CONTRACTS_DIR / f"{sym.replace('@', '_')}_m1.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(timezone(timedelta(hours=3)))
    df = df[df["timestamp"] >= cutoff]
    df["minute"] = df["timestamp"].dt.floor("min")
    return df.groupby("minute")["close"].last()


def load_warmup(lookback_days: int) -> deque:
    """Seed the in-memory deque from contract CSVs using the active pair at each minute."""
    pairs = load_pairs()
    now = pd.Timestamp.now(tz=timezone(timedelta(hours=3)))
    cutoff = now - pd.Timedelta(days=lookback_days)

    cache: dict[str, pd.Series] = {}
    for pair in pairs:
        pair_end = pd.Timestamp(pair["end"], tz=timezone(timedelta(hours=3)))
        pair_start = pd.Timestamp(pair["start"], tz=timezone(timedelta(hours=3)))
        if pair_end < cutoff or pair_start > now:
            continue
        for sym in (pair["rtsx"], pair["xnym"]):
            if sym not in cache:
                cache[sym] = _load_contract_series(sym, cutoff)

    all_minutes = sorted({m for s in cache.values() for m in s.index if cutoff <= m <= now})

    spreads: deque = deque(maxlen=SPREAD_WINDOW)
    for minute in all_minutes:
        minute_date = minute.date()
        pair = next(
            (p for i, p in enumerate(pairs)
             if date.fromisoformat(p["start"]) <= minute_date < date.fromisoformat(p["end"])
             and not (_trading_days_until(date.fromisoformat(p["end"])) <= ROLL_DAYS_BEFORE
                      and i + 1 < len(pairs))),
            None,
        )
        if pair is None:
            continue
        rs = cache.get(pair["rtsx"])
        xs = cache.get(pair["xnym"])
        if rs is None or xs is None:
            continue
        if minute not in rs.index or minute not in xs.index:
            continue
        spreads.append(float(rs[minute]) - float(xs[minute]))

    log.info(f"Warmup loaded: {len(spreads)} spread samples from last {lookback_days} days")
    return spreads


# ── M1 bar builder ─────────────────────────────────────────────────────────

class BarBuilder:
    """Aggregates real-time ticks into completed M1 bars."""

    def __init__(self) -> None:
        self._current: dict[str, dict] = {}
        self._minute: dict[str, datetime] = {}
        self.completed: list[dict] = []

    def update(self, symbol: str, price: float, ts: datetime) -> None:
        minute = ts.replace(second=0, microsecond=0)
        if symbol not in self._minute or self._minute[symbol] != minute:
            if symbol in self._current:
                self.completed.append(self._current[symbol])
            self._minute[symbol] = minute
            self._current[symbol] = {
                "timestamp": minute.isoformat(),
                "open": price, "high": price, "low": price, "close": price,
                "volume": 0, "contract": symbol,
            }
        else:
            bar = self._current[symbol]
            bar["high"] = max(bar["high"], price)
            bar["low"] = min(bar["low"], price)
            bar["close"] = price

    def flush(self) -> list[dict]:
        done = list(self.completed)
        self.completed.clear()
        return done


def append_bars_to_csv(bars: list[dict]) -> None:
    by_contract: dict[str, list[dict]] = {}
    for b in bars:
        by_contract.setdefault(b["contract"], []).append(b)
    for sym, rows in by_contract.items():
        path = CONTRACTS_DIR / f"{sym.replace('@', '_')}_m1.csv"
        df = pd.DataFrame(rows)
        df.to_csv(path, mode="a", header=not path.exists(), index=False)
        log.info(f"Appended {len(df)} M1 bars → {path.name}")


# ── Position ───────────────────────────────────────────────────────────────

@dataclass
class Position:
    rtsx_sym: str
    xnym_sym: str
    pos_dir: int            # +1 = long spread (long RTSX/short XNYM), -1 = short spread
    qty: int
    entry_rtsx: float
    entry_xnym: float
    entry_spread: float     # = entry_rtsx - entry_xnym
    entry_time: datetime
    entry_comm: float
    min_capital: float      # capital committed at entry (for % P&L)

    def gross_pnl(self, rtsx_px: float, xnym_px: float) -> float:
        exit_spread = rtsx_px - xnym_px
        return (exit_spread - self.entry_spread) * self.pos_dir * self.qty


# ── Strategy state ─────────────────────────────────────────────────────────

@dataclass
class State:
    position: Optional[Position] = None
    total_pnl: float = 0.0
    trade_count: int = 0
    wins: int = 0
    losses: int = 0
    rtsx_price: Optional[float] = None
    xnym_price: Optional[float] = None
    rtsx_ts: float = 0.0            # monotonic timestamp of last RTSX tick
    xnym_ts: float = 0.0            # monotonic timestamp of last XNYM tick
    last_sample_ts: float = 0.0     # monotonic timestamp of last signal evaluation
    last_status_ts: float = 0.0
    current_pair: Optional[dict] = None
    spreads: deque = field(default_factory=lambda: deque(maxlen=SPREAD_WINDOW))


# ── Orders ─────────────────────────────────────────────────────────────────

def _calc_qty(rtsx_px: float, xnym_px: float) -> int:
    total_cost = rtsx_px * (1 + COMM_RTSX) + xnym_px * (1 + COMM_XNYM)
    return max(1, int(DEPOSIT / total_cost))


# ── Trade execution ────────────────────────────────────────────────────────

async def open_position(
    arena: ArenaClient,
    state: State,
    z: float,
    pair: dict,
) -> None:
    rtsx_px = state.rtsx_price
    xnym_px = state.xnym_price
    qty = _calc_qty(rtsx_px, xnym_px)

    if z > 0:
        rtsx_side, xnym_side = SIDE_SELL, SIDE_BUY
        pos_dir = -1
        label = f"SHORT_SPREAD  SELL {pair['rtsx']} / BUY {pair['xnym']}"
    else:
        rtsx_side, xnym_side = SIDE_BUY, SIDE_SELL
        pos_dir = 1
        label = f"LONG_SPREAD   BUY {pair['rtsx']} / SELL {pair['xnym']}"

    log.info(f"┌─ OPEN  {label}  z={z:+.4f}  qty={qty}")

    r_rtsx = await arena.place_order(pair["rtsx"], rtsx_side, qty)
    r_xnym = await arena.place_order(pair["xnym"], xnym_side, qty)

    # Use actual execution prices from Arena; fall back to last quote on error
    exec_rtsx = r_rtsx.execution_price if r_rtsx else rtsx_px
    exec_xnym = r_xnym.execution_price if r_xnym else xnym_px
    entry_comm = (r_rtsx.commission if r_rtsx else 0.0) + (r_xnym.commission if r_xnym else 0.0)
    entry_spread = exec_rtsx - exec_xnym
    min_capital = exec_rtsx * qty + exec_xnym * qty

    log.info(
        f"│  RTSX={exec_rtsx:.4f}  XNYM={exec_xnym:.4f}  spread={entry_spread:.4f}\n"
        f"│  capital={min_capital:.2f}  entry_comm={entry_comm:.4f}"
    )

    state.position = Position(
        rtsx_sym=pair["rtsx"],
        xnym_sym=pair["xnym"],
        pos_dir=pos_dir,
        qty=qty,
        entry_rtsx=exec_rtsx,
        entry_xnym=exec_xnym,
        entry_spread=entry_spread,
        entry_time=datetime.now(timezone.utc),
        entry_comm=entry_comm,
        min_capital=min_capital,
    )


async def close_position(
    arena: ArenaClient,
    state: State,
    reason: str,
    z: float,
) -> None:
    pos = state.position
    if pos is None:
        return

    if pos.pos_dir == 1:
        rtsx_side, xnym_side = SIDE_SELL, SIDE_BUY
    else:
        rtsx_side, xnym_side = SIDE_BUY, SIDE_SELL

    log.info(f"└─ CLOSE [{reason}]  z={z:+.4f}")

    r_rtsx = await arena.place_order(pos.rtsx_sym, rtsx_side, pos.qty)
    r_xnym = await arena.place_order(pos.xnym_sym, xnym_side, pos.qty)

    exit_rtsx = r_rtsx.execution_price if r_rtsx else state.rtsx_price
    exit_xnym = r_xnym.execution_price if r_xnym else state.xnym_price
    exit_comm = (r_rtsx.commission if r_rtsx else 0.0) + (r_xnym.commission if r_xnym else 0.0)

    gross = pos.gross_pnl(exit_rtsx, exit_xnym)
    net = gross - pos.entry_comm - exit_comm
    total_comm = pos.entry_comm + exit_comm

    state.total_pnl += net
    state.trade_count += 1
    if net > 0:
        state.wins += 1
    else:
        state.losses += 1

    held = datetime.now(timezone.utc) - pos.entry_time
    trade_ret = net / pos.min_capital * 100
    total_ret = state.total_pnl / pos.min_capital * 100
    exit_spread = exit_rtsx - exit_xnym
    side_label = "LONG_SPREAD" if pos.pos_dir == 1 else "SHORT_SPREAD"

    log.info(
        f"   {side_label}  held={str(held).split('.')[0]}\n"
        f"   RTSX {pos.entry_rtsx:.4f}→{exit_rtsx:.4f}  XNYM {pos.entry_xnym:.4f}→{exit_xnym:.4f}\n"
        f"   spread {pos.entry_spread:.4f}→{exit_spread:.4f}\n"
        f"   gross={gross:+.4f}  comm={total_comm:.4f}  net={net:+.4f}  trade_ret={trade_ret:+.4f}%\n"
        f"   ═══ total_pnl={state.total_pnl:+.4f}  total_ret={total_ret:+.4f}%"
        f"  trades={state.trade_count} (W{state.wins}/L{state.losses})"
    )

    state.position = None


# ── Shutdown / summary ─────────────────────────────────────────────────────

def print_summary(state: State) -> None:
    capital = state.position.min_capital if state.position else DEPOSIT
    total_ret = state.total_pnl / capital * 100 if capital else 0.0
    log.info(
        f"═══ FINAL SUMMARY ═══\n"
        f"trades={state.trade_count}  wins={state.wins}  losses={state.losses}\n"
        f"total_pnl={state.total_pnl:+.4f}  total_ret={total_ret:+.4f}%"
    )


# ── Main loop ──────────────────────────────────────────────────────────────

async def run_strategy(
    quotes_client: AsyncFinamClient,
    arena: ArenaClient,
    state: State,
    stop_event: asyncio.Event,
) -> None:
    pairs = load_pairs()
    bar_builder = BarBuilder()
    last_day = date.today()

    while not stop_event.is_set():
        pair = active_pair(pairs)
        if pair is None:
            log.warning("No active pair for today. Retrying in 60s...")
            await asyncio.sleep(60)
            continue

        if state.current_pair != pair:
            if state.position:
                log.warning(f"Closing position before rollover to {pair['rtsx']}")
                z = _zscore(state)
                await close_position(arena, state, "ROLLOVER", z or 0.0)

            state.current_pair = pair
            state.spreads = load_warmup(LOOKBACK_DAYS)
            log.info(f"Active pair  {pair['rtsx']} ↔ {pair['xnym']}")

        symbols = [pair["rtsx"], pair["xnym"]]
        log.info(f"Subscribing quotes: {symbols}")

        try:
            async for tick in quotes_client.market_data.SubscribeQuote(
                SubscribeQuoteRequest(symbols=symbols)
            ):
                if stop_event.is_set():
                    return

                sym = getattr(tick, "symbol", None)
                if sym not in symbols:
                    continue

                # Extract price
                raw_price = None
                if hasattr(tick, "last_price") and tick.last_price.value:
                    try:
                        raw_price = float(tick.last_price.value)
                    except (ValueError, TypeError):
                        pass
                if not raw_price and hasattr(tick, "bid") and tick.bid.value:
                    try:
                        raw_price = float(tick.bid.value)
                    except (ValueError, TypeError):
                        pass
                if not raw_price or raw_price <= 0:
                    continue

                now_ts = time.monotonic()
                now_dt = datetime.now(timezone.utc)
                bar_builder.update(sym, raw_price, now_dt)

                if sym == pair["rtsx"]:
                    state.rtsx_price = raw_price
                    state.rtsx_ts = now_ts
                elif sym == pair["xnym"]:
                    state.xnym_price = raw_price
                    state.xnym_ts = now_ts

                # ── Daily housekeeping ──────────────────────────────────────
                today = date.today()
                if today != last_day:
                    bars = bar_builder.flush()
                    append_bars_to_csv(bars)
                    last_day = today
                    state.spreads = load_warmup(LOOKBACK_DAYS)
                    new_pair = active_pair(pairs)
                    if new_pair != pair:
                        break

                # ── Stale quote guard ───────────────────────────────────────
                if state.rtsx_price is None or state.xnym_price is None:
                    continue
                if (now_ts - state.rtsx_ts > STALE_QUOTE_SEC or
                        now_ts - state.xnym_ts > STALE_QUOTE_SEC):
                    log.warning("Stale quote detected, skipping sample")
                    continue

                # ── Throttle ────────────────────────────────────────────────
                if now_ts - state.last_sample_ts < SAMPLE_SEC:
                    continue
                state.last_sample_ts = now_ts

                # ── Add sample to rolling window ────────────────────────────
                state.spreads.append(state.rtsx_price - state.xnym_price)

                # ── Signal logic ────────────────────────────────────────────
                z = _zscore(state)
                if z is None:
                    log.debug(f"Warming up: {len(state.spreads)}/{WARMUP_MIN_POINTS} samples")
                    continue

                pos = state.position
                if pos is not None:
                    if now_ts - state.last_status_ts >= STATUS_INTERVAL:
                        upnl = pos.gross_pnl(state.rtsx_price, state.xnym_price)
                        upnl_ret = upnl / pos.min_capital * 100
                        log.info(
                            f"STATUS  z={z:+.4f}  spread={state.rtsx_price - state.xnym_price:.4f}"
                            f"  unrealized={upnl:+.4f} ({upnl_ret:+.4f}%)"
                            f"  total_pnl={state.total_pnl:+.4f}"
                        )
                        state.last_status_ts = now_ts

                    if abs(z) < Z_CLOSE:
                        await close_position(arena, state, "CONVERGE", z)
                    elif abs(z) > Z_STOP:
                        await close_position(arena, state, "STOPLOSS", z)
                else:
                    if abs(z) > Z_OPEN:
                        await open_position(arena, state, z, pair)

        except grpc.RpcError as exc:
            log.error(f"gRPC error: {exc.code().name} — {exc.details()}  reconnecting in {RECONNECT_DELAY}s...")
            raise
        except Exception as exc:
            log.error(f"Stream error: {exc}  reconnecting in {RECONNECT_DELAY}s...")
            raise


def _zscore(state: State) -> Optional[float]:
    mu, sigma = _spread_stats(state.spreads)
    if mu is None or state.rtsx_price is None or state.xnym_price is None:
        return None
    spread = state.rtsx_price - state.xnym_price
    return (spread - mu) / sigma


# ── Entry point ────────────────────────────────────────────────────────────

async def main() -> None:
    load_dotenv(BASE_DIR / ".env")

    finam_api_key = os.environ.get("FINAM_API_KEY")
    arena_api_token = os.environ.get("ARENA_API_TOKEN")
    arena_account_id_str = os.environ.get("ARENA_ACCOUNT_ID")

    if not finam_api_key:
        raise RuntimeError("FINAM_API_KEY not set — needed for gRPC quotes.")
    if not arena_api_token or not arena_account_id_str:
        raise RuntimeError("ARENA_API_TOKEN and ARENA_ACCOUNT_ID not set — needed for order execution.")

    arena_account_id = int(arena_account_id_str)

    log.info(
        f"NG Arbitrage starting\n"
        f"Deposit={DEPOSIT:,.0f}  Z_open={Z_OPEN}  Z_close={Z_CLOSE}  Z_stop={Z_STOP}\n"
        f"Sample={SAMPLE_SEC}s  Stale={STALE_QUOTE_SEC}s  Window={SPREAD_WINDOW}pts\n"
        f"Lookback={LOOKBACK_DAYS}d  Roll={ROLL_DAYS_BEFORE} trading days early\n"
        f"Quotes: Finam gRPC  |  Orders: Arena REST (account={arena_account_id})"
    )

    log.info("Refreshing historical M1 data...")
    refresh_history()

    state = State()
    stop_event = asyncio.Event()

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop_event.set)

    try:
        async with ArenaClient(arena_api_token, arena_account_id) as arena:
            while not stop_event.is_set():
                try:
                    async with AsyncFinamClient(secret=finam_api_key) as quotes:
                        await run_strategy(quotes, arena, state, stop_event)
                except Exception as exc:
                    if stop_event.is_set():
                        break
                    log.error(f"Client error: {exc}  restarting in {RECONNECT_DELAY}s...")
                    await asyncio.sleep(RECONNECT_DELAY)
    finally:
        print_summary(state)


if __name__ == "__main__":
    asyncio.run(main())
