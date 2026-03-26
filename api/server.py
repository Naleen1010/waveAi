"""
WaveAI Pro — FastAPI Server
REST API + WebSocket for live signal delivery.

Endpoints:
  GET  /signal/{pair}/{timeframe}   — Single signal
  GET  /scan                        — Scan all pairs, return valid signals
  GET  /pairs                       — List all supported pairs
  GET  /timeframes                  — List all supported timeframes
  WS   /ws/signals                  — WebSocket: push signals as they generate
  WS   /ws/stream/{pair}/{tf}       — WebSocket: stream live signals for one pair

Run with:
  uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
from typing import List, Optional

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from pydantic import BaseModel

from config.settings     import ALL_PAIRS, TIMEFRAMES
from core.data_feed      import BinanceRestFeed, BinanceWSFeed, CandleBuffer
from models.ensemble     import EnsemblePredictor
from signals.signal_generator import SignalGenerator, MarketScanner, TradingSignal


# ─── APP SETUP ────────────────────────────────────────────────────────────────

app = FastAPI(
    title       = "WaveAI Pro",
    description = "Elliott Wave AI Crypto Trading Signal Engine",
    version     = "2.4.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── GLOBAL STATE ────────────────────────────────────────────────────────────

class AppState:
    ensemble:  EnsemblePredictor
    generator: SignalGenerator
    scanner:   MarketScanner
    buffer:    CandleBuffer
    ws_clients: List[WebSocket]

state = AppState()


# ─── STARTUP ─────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    logger.info("Starting WaveAI Pro server…")

    # Initialise models
    state.ensemble  = EnsemblePredictor()
    state.generator = SignalGenerator(state.ensemble)
    state.buffer    = CandleBuffer(max_candles=500)
    state.scanner   = MarketScanner(state.generator, state.buffer)
    state.ws_clients = []

    # Seed buffer with historical data for top pairs / key timeframes
    seed_pairs = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"]
    seed_tfs   = ["1h", "4h", "1d"]

    async with BinanceRestFeed() as feed:
        for pair in seed_pairs:
            data = await feed.fetch_multi_timeframe(pair, seed_tfs)
            for tf, df in data.items():
                if not df.empty:
                    state.buffer.seed(pair, tf, df)
                    logger.info(f"Seeded {pair}/{tf}: {len(df)} candles")

    # Start live WebSocket feed
    asyncio.create_task(_run_ws_feed())

    # Start periodic scanner
    asyncio.create_task(_periodic_scanner())

    logger.info("WaveAI Pro server ready ✅")


# ─── BACKGROUND TASKS ────────────────────────────────────────────────────────

async def _run_ws_feed():
    """Subscribe to Binance kline streams for live updates."""
    async def on_candle(symbol, interval, candle):
        state.buffer.update(symbol, interval, candle)

    ws_feed = BinanceWSFeed(on_candle=on_candle)
    await ws_feed.subscribe(
        pairs=["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT"],
        timeframes=["1m","5m","15m","1h","4h","1d"],
    )


async def _periodic_scanner():
    """Run market scan every 60 seconds and push signals to WebSocket clients."""
    while True:
        await asyncio.sleep(60)
        try:
            signals = await state.scanner.scan_all(
                pairs=["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT"],
                timeframes=["1h","4h","1d"],
            )
            if signals and state.ws_clients:
                payload = json.dumps({
                    "event": "scan_complete",
                    "count": len(signals),
                    "signals": [s.to_dict() for s in signals],
                })
                dead = []
                for ws in state.ws_clients:
                    try:
                        await ws.send_text(payload)
                    except Exception:
                        dead.append(ws)
                for ws in dead:
                    state.ws_clients.remove(ws)
        except Exception as e:
            logger.error(f"Scanner error: {e}")


# ─── REST ENDPOINTS ───────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"name": "WaveAI Pro", "version": "2.4.0", "status": "running"}


@app.get("/pairs")
def get_pairs():
    return {"pairs": ALL_PAIRS, "count": len(ALL_PAIRS)}


@app.get("/timeframes")
def get_timeframes():
    return {"timeframes": TIMEFRAMES}


@app.get("/signal/{pair}/{timeframe}")
async def get_signal(pair: str, timeframe: str):
    """
    Generate a fresh signal for one pair + timeframe.
    Fetches live data from Binance, runs the full pipeline.
    """
    pair = pair.upper()
    if not pair.endswith("USDT"):
        pair += "USDT"
    if timeframe not in TIMEFRAMES:
        raise HTTPException(400, f"Invalid timeframe. Use: {list(TIMEFRAMES.keys())}")

    # Try buffer first
    df = state.buffer.get(pair, timeframe)

    # Fetch if not in buffer
    if df is None or len(df) < 60:
        async with BinanceRestFeed() as feed:
            df = await feed.fetch_ohlcv(pair, timeframe, limit=200)
        if df.empty:
            raise HTTPException(404, f"No data for {pair}/{timeframe}")
        state.buffer.seed(pair, timeframe, df)

    sig = state.generator.generate(df, pair, timeframe)
    return sig.to_dict()


@app.get("/scan")
async def scan_market(
    pairs:     Optional[str] = None,     # Comma-separated, e.g. "BTCUSDT,ETHUSDT"
    timeframe: Optional[str] = "4h",
    min_conf:  Optional[float] = 60.0,
):
    """
    Scan pairs for valid Elliott Wave signals.
    Returns only signals above min_conf threshold.
    """
    pair_list = pairs.split(",") if pairs else ["BTCUSDT","ETHUSDT","SOLUSDT","BNBUSDT","XRPUSDT"]

    # Ensure data is loaded
    async with BinanceRestFeed() as feed:
        all_data = await feed.fetch_all_pairs(timeframe, pair_list)
    for pair, df in all_data.items():
        state.buffer.seed(pair, timeframe, df)

    signals = await state.scanner.scan_all(pair_list, [timeframe])
    filtered = [s.to_dict() for s in signals if s.confidence >= min_conf]
    filtered.sort(key=lambda s: -s["confidence"])

    return {
        "scanned":  len(pair_list),
        "signals":  len(filtered),
        "timeframe": timeframe,
        "results":  filtered,
    }


@app.get("/scan/all")
async def scan_all_timeframes(min_conf: float = 65.0):
    """
    Full market scan across all timeframes.
    Returns signals grouped by timeframe.
    """
    results: dict = {}
    for tf in TIMEFRAMES:
        signals = await state.scanner.scan_all(
            pairs=ALL_PAIRS[:20],   # Top 20 for speed
            timeframes=[tf],
        )
        valid = [s.to_dict() for s in signals if s.confidence >= min_conf]
        if valid:
            results[tf] = sorted(valid, key=lambda s: -s["confidence"])

    return {"timeframes_scanned": len(TIMEFRAMES), "results": results}


# ─── WEBSOCKET ENDPOINTS ──────────────────────────────────────────────────────

@app.websocket("/ws/signals")
async def ws_signals(websocket: WebSocket):
    """
    WebSocket connection: receive periodic scan results.
    Messages are pushed automatically every 60s by the scanner.
    Client can also send {"action":"signal","pair":"BTCUSDT","tf":"4h"} for on-demand.
    """
    await websocket.accept()
    state.ws_clients.append(websocket)
    try:
        # Send welcome message
        await websocket.send_json({
            "event": "connected",
            "message": "WaveAI Pro WebSocket connected. Signals pushed every 60s.",
        })
        # Keep alive — listen for client requests
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
                if msg.get("action") == "signal":
                    pair = msg.get("pair", "BTCUSDT")
                    tf   = msg.get("tf", "4h")
                    df   = state.buffer.get(pair, tf)
                    if df is None:
                        async with BinanceRestFeed() as feed:
                            df = await feed.fetch_ohlcv(pair, tf, 200)
                        state.buffer.seed(pair, tf, df)
                    sig = state.generator.generate(df, pair, tf)
                    await websocket.send_json({
                        "event":  "signal",
                        "signal": sig.to_dict(),
                    })
            except json.JSONDecodeError:
                pass

    except WebSocketDisconnect:
        state.ws_clients.remove(websocket)
        logger.info("WebSocket client disconnected")


@app.websocket("/ws/stream/{pair}/{timeframe}")
async def ws_stream(websocket: WebSocket, pair: str, timeframe: str):
    """
    WebSocket: stream live signals for a specific pair/timeframe.
    Generates a new signal whenever a candle closes for this pair.
    """
    await websocket.accept()
    pair = pair.upper()
    if not pair.endswith("USDT"):
        pair += "USDT"

    logger.info(f"WS stream opened: {pair}/{timeframe}")
    try:
        last_candle_ts = None
        while True:
            df = state.buffer.get(pair, timeframe)
            if df is not None and len(df) > 0:
                ts = str(df.index[-1])
                if ts != last_candle_ts:
                    last_candle_ts = ts
                    sig = state.generator.generate(df, pair, timeframe)
                    await websocket.send_json({
                        "event":  "candle_close",
                        "signal": sig.to_dict(),
                    })
            await asyncio.sleep(5)    # Check every 5 seconds
    except WebSocketDisconnect:
        logger.info(f"WS stream closed: {pair}/{timeframe}")


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api.server:app", host="0.0.0.0", port=8000, reload=False)
