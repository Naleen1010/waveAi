"""
WaveAI Pro — Data Feed
Fetches OHLCV candles from Binance REST API and subscribes to live kline streams.
Supports all pairs and all timeframes defined in settings.
"""

import asyncio
import json
import time
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional

import aiohttp
import numpy as np
import pandas as pd
import websockets
from loguru import logger

from config.settings import ALL_PAIRS, BASE_URL, TIMEFRAMES, WS_URL


# ─── OHLCV COLUMN NAMES ──────────────────────────────────────────────────────

OHLCV_COLS = ["timestamp", "open", "high", "low", "close", "volume",
              "close_time", "quote_volume", "trades",
              "taker_buy_base", "taker_buy_quote", "ignore"]


# ─── REST FETCHER ─────────────────────────────────────────────────────────────

class BinanceRestFeed:
    """
    Fetches historical OHLCV candles from Binance REST API.
    Handles rate limiting, pagination, and data cleaning.
    """

    def __init__(self, session: Optional[aiohttp.ClientSession] = None):
        self._session = session
        self._owned   = session is None

    async def __aenter__(self):
        if self._owned:
            self._session = aiohttp.ClientSession()
        return self

    async def __aexit__(self, *_):
        if self._owned and self._session:
            await self._session.close()

    async def fetch_ohlcv(
        self,
        symbol:    str,
        interval:  str,
        limit:     int = 300,
        start_ms:  Optional[int] = None,
    ) -> pd.DataFrame:
        """
        Fetch up to `limit` candles for (symbol, interval).
        Returns a DataFrame with columns: open, high, low, close, volume
        indexed by UTC datetime.
        """
        params: Dict = {"symbol": symbol.upper(), "interval": interval, "limit": limit}
        if start_ms:
            params["startTime"] = start_ms

        url = f"{BASE_URL}/api/v3/klines"
        try:
            async with self._session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=10)) as resp:
                resp.raise_for_status()
                raw = await resp.json()
        except Exception as exc:
            logger.error(f"REST fetch failed {symbol}/{interval}: {exc}")
            return pd.DataFrame()

        df = pd.DataFrame(raw, columns=OHLCV_COLS)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df.set_index("timestamp", inplace=True)

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = df[col].astype(float)

        return df[["open", "high", "low", "close", "volume"]].copy()

    async def fetch_multi_timeframe(
        self,
        symbol: str,
        timeframes: Optional[List[str]] = None,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV for all timeframes concurrently.
        Returns {timeframe: DataFrame}.
        """
        tfs = timeframes or list(TIMEFRAMES.keys())
        tasks = {
            tf: self.fetch_ohlcv(symbol, tf, TIMEFRAMES[tf]["candles"])
            for tf in tfs
        }
        results = await asyncio.gather(*tasks.values(), return_exceptions=True)
        return {
            tf: (res if isinstance(res, pd.DataFrame) else pd.DataFrame())
            for tf, res in zip(tasks.keys(), results)
        }

    async def fetch_all_pairs(
        self,
        timeframe: str = "4h",
        pairs: Optional[List[str]] = None,
        batch_size: int = 10,
    ) -> Dict[str, pd.DataFrame]:
        """
        Fetch OHLCV for all pairs with rate-limit-aware batching.
        """
        pair_list = pairs or ALL_PAIRS
        all_data: Dict[str, pd.DataFrame] = {}
        limit = TIMEFRAMES.get(timeframe, {}).get("candles", 200)

        for i in range(0, len(pair_list), batch_size):
            batch = pair_list[i: i + batch_size]
            tasks = {p: self.fetch_ohlcv(p, timeframe, limit) for p in batch}
            results = await asyncio.gather(*tasks.values(), return_exceptions=True)
            for pair, res in zip(tasks.keys(), results):
                if isinstance(res, pd.DataFrame) and not res.empty:
                    all_data[pair] = res
            await asyncio.sleep(0.2)   # Gentle rate-limit pause between batches

        logger.info(f"Fetched {len(all_data)}/{len(pair_list)} pairs for {timeframe}")
        return all_data


# ─── WEBSOCKET LIVE FEED ──────────────────────────────────────────────────────

class BinanceWSFeed:
    """
    Subscribes to Binance kline WebSocket streams for real-time candle updates.
    Calls on_candle(symbol, timeframe, candle_dict) whenever a candle closes.
    """

    def __init__(self, on_candle: Callable):
        self.on_candle    = on_candle
        self._ws          = None
        self._subscribed  = set()
        self._running     = False

    def _stream_name(self, symbol: str, interval: str) -> str:
        return f"{symbol.lower()}@kline_{interval}"

    async def subscribe(self, pairs: List[str], timeframes: List[str]):
        """Start streaming for given pairs × timeframes."""
        streams = [
            self._stream_name(p, tf)
            for p in pairs
            for tf in timeframes
        ]
        # Binance supports up to 1024 streams per connection
        # For large sets, chunk into multiple connections
        chunk_size = 200
        self._running = True
        tasks = [
            self._run_connection(streams[i: i + chunk_size])
            for i in range(0, len(streams), chunk_size)
        ]
        await asyncio.gather(*tasks)

    async def _run_connection(self, streams: List[str]):
        combined = "/".join(streams)
        url = f"wss://stream.binance.com:9443/stream?streams={combined}"

        while self._running:
            try:
                async with websockets.connect(url, ping_interval=20) as ws:
                    logger.info(f"WS connected: {len(streams)} streams")
                    async for raw in ws:
                        await self._handle_message(raw)
            except Exception as exc:
                logger.warning(f"WS disconnected ({exc}), reconnecting in 5s…")
                await asyncio.sleep(5)

    async def _handle_message(self, raw: str):
        try:
            msg  = json.loads(raw)
            data = msg.get("data", msg)
            if data.get("e") != "kline":
                return

            k = data["k"]
            if not k["x"]:            # Only emit on candle CLOSE
                return

            symbol    = data["s"]
            interval  = k["i"]
            candle = {
                "timestamp": datetime.fromtimestamp(k["t"] / 1000, tz=timezone.utc),
                "open":   float(k["o"]),
                "high":   float(k["h"]),
                "low":    float(k["l"]),
                "close":  float(k["c"]),
                "volume": float(k["v"]),
            }
            await self.on_candle(symbol, interval, candle)

        except Exception as exc:
            logger.error(f"WS message parse error: {exc}")

    def stop(self):
        self._running = False


# ─── CANDLE BUFFER ────────────────────────────────────────────────────────────

class CandleBuffer:
    """
    In-memory rolling buffer of OHLCV candles per (symbol, timeframe).
    Updated by the WebSocket feed; used by the signal engine.
    """

    def __init__(self, max_candles: int = 500):
        self._max      = max_candles
        self._buffers: Dict[str, pd.DataFrame] = {}

    def _key(self, symbol: str, timeframe: str) -> str:
        return f"{symbol}_{timeframe}"

    def seed(self, symbol: str, timeframe: str, df: pd.DataFrame):
        """Load historical candles as the initial buffer."""
        key = self._key(symbol, timeframe)
        self._buffers[key] = df.tail(self._max).copy()

    def update(self, symbol: str, timeframe: str, candle: dict):
        """Append a closed candle to the buffer, drop oldest if needed."""
        key = self._key(symbol, timeframe)
        new_row = pd.DataFrame([candle]).set_index("timestamp")
        if key not in self._buffers:
            self._buffers[key] = new_row
        else:
            buf = self._buffers[key]
            # Replace last candle if same timestamp, else append
            if not buf.empty and buf.index[-1] == candle["timestamp"]:
                buf.iloc[-1] = new_row.iloc[0]
            else:
                buf = pd.concat([buf, new_row])
            self._buffers[key] = buf.tail(self._max)

    def get(self, symbol: str, timeframe: str) -> Optional[pd.DataFrame]:
        return self._buffers.get(self._key(symbol, timeframe))

    def all_keys(self):
        return list(self._buffers.keys())
