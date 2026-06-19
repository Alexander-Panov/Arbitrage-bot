"""
Finam Arena REST client for order execution in the trading competition.
Base URL: https://arena.finam.ru/v1
JWT tokens expire in 15 min — refreshed automatically before each request.
"""

import logging
import time
from dataclasses import dataclass
from typing import Optional

import aiohttp

_BASE = "https://arena.finam.ru"
_TOKEN_TTL = 14 * 60  # refresh 1 min before expiry

log = logging.getLogger("ng_arb.arena")

SIDE_BUY = "SIDE_BUY"
SIDE_SELL = "SIDE_SELL"


@dataclass
class OrderResult:
    order_id: str
    symbol: str
    side: str
    quantity: float
    execution_price: float
    commission: float


class ArenaClient:
    """Async REST client for Finam Arena with automatic JWT refresh."""

    def __init__(self, api_token: str, account_id: int) -> None:
        self._api_token = api_token
        self.account_id = account_id
        self._jwt: Optional[str] = None
        self._jwt_expires_at: float = 0.0
        self._session: Optional[aiohttp.ClientSession] = None

    async def __aenter__(self) -> "ArenaClient":
        self._session = aiohttp.ClientSession(_BASE)
        await self._refresh_token()
        return self

    async def __aexit__(self, *_) -> None:
        if self._session:
            await self._session.close()
            self._session = None

    async def _refresh_token(self) -> None:
        async with self._session.post("/v1/sessions", json={"secret": self._api_token}) as resp:
            if not resp.ok:
                text = await resp.text()
                raise RuntimeError(f"Arena auth failed [{resp.status}]: {text}")
            data = await resp.json()
        self._jwt = data["token"]
        self._jwt_expires_at = time.monotonic() + _TOKEN_TTL
        log.debug("Arena JWT refreshed")

    async def _ensure_token(self) -> None:
        if not self._jwt or time.monotonic() >= self._jwt_expires_at:
            await self._refresh_token()

    def _headers(self) -> dict:
        return {"Authorization": f"Bearer {self._jwt}"}

    async def place_order(self, symbol: str, side: str, qty: int) -> Optional[OrderResult]:
        """
        Place a market order on Arena.
        side: SIDE_BUY or SIDE_SELL (use constants from this module).
        Returns OrderResult with actual execution_price and commission, or None on error.
        """
        await self._ensure_token()
        payload = {
            "symbol": symbol,
            "side": side,
            "quantity": {"value": str(qty)},
        }
        try:
            async with self._session.post(
                f"/v1/accounts/{self.account_id}/orders",
                json=payload,
                headers=self._headers(),
            ) as resp:
                if not resp.ok:
                    text = await resp.text()
                    log.error(f"Arena order failed [{resp.status}]  {side} {symbol} ×{qty}: {text}")
                    return None
                data = await resp.json()
        except Exception as exc:
            log.error(f"Arena order error  {side} {symbol} ×{qty}: {exc}")
            return None

        o = data["order"]
        result = OrderResult(
            order_id=data["order_id"],
            symbol=o["symbol"],
            side=o["side"],
            quantity=float(o["quantity"]["value"]),
            execution_price=float(o["execution_price"]["value"]),
            commission=float(o["commission"]["value"]),
        )
        log.info(
            f"Arena  {result.side:<10}  {result.symbol:<16}  ×{result.quantity:.0f}"
            f"  price={result.execution_price:.4f}  comm={result.commission:.4f}"
            f"  id={result.order_id}"
        )
        return result

    async def get_account(self) -> dict:
        """Return current account state: equity, cash, available_cash, positions."""
        await self._ensure_token()
        async with self._session.get(
            f"/v1/accounts/{self.account_id}",
            headers=self._headers(),
        ) as resp:
            if not resp.ok:
                text = await resp.text()
                raise RuntimeError(f"Arena get_account failed [{resp.status}]: {text}")
            return await resp.json()
