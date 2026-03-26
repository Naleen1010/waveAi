"""
WaveAI Pro — Main Entry Point
==============================
Starts the API server or runs a CLI scan.

Usage:
  python main.py                     # Start API server (default)
  python main.py --scan BTC 4h       # Run single signal, print result
  python main.py --scan-all 4h       # Scan all pairs on 4h
  python main.py --train             # Train models on historical data
"""

import argparse
import asyncio
import json
import sys

from loguru import logger
from rich.console import Console
from rich.table import Table
from rich import print as rprint

console = Console()


def parse_args():
    p = argparse.ArgumentParser(description="WaveAI Pro — Elliott Wave Signal Engine")
    p.add_argument("--mode", choices=["server","scan","scan-all","train"],
                   default="server", help="Run mode")
    p.add_argument("--pair",      default="BTCUSDT",  help="Trading pair")
    p.add_argument("--timeframe", default="4h",       help="Timeframe")
    p.add_argument("--min-conf",  type=float, default=60.0, help="Min confidence %")
    p.add_argument("--port",      type=int, default=8000,   help="API server port")
    return p.parse_args()


async def run_scan(pair: str, timeframe: str):
    """Run a single signal scan and print results."""
    from core.data_feed       import BinanceRestFeed
    from models.ensemble      import EnsemblePredictor
    from signals.signal_generator import SignalGenerator

    console.print(f"\n[bold cyan]WaveAI Pro[/bold cyan] — Scanning {pair}/{timeframe}…\n")

    ensemble  = EnsemblePredictor()
    generator = SignalGenerator(ensemble)

    async with BinanceRestFeed() as feed:
        df = await feed.fetch_ohlcv(pair, timeframe, limit=200)

    if df.empty:
        console.print(f"[red]No data returned for {pair}/{timeframe}[/red]")
        return

    sig = generator.generate(df, pair, timeframe)

    # Pretty print
    color = "green" if sig.signal == "LONG" else "red" if sig.signal == "SHORT" else "yellow"
    console.print(f"[bold {color}]{'='*50}[/bold {color}]")
    console.print(f"  Signal:       [{color}]{sig.signal}[/{color}]")
    console.print(f"  Pair:         {sig.pair} / {sig.timeframe}")
    console.print(f"  Wave:         {sig.wave_current} ({sig.wave_phase})")
    console.print(f"  Confidence:   {sig.confidence:.1f}%")
    console.print(f"  Entry:        ${sig.entry_price:,.4f}")
    console.print(f"  Stop Loss:    ${sig.stop_loss:,.4f}  ({sig.sl_pct:.1f}%)")
    console.print(f"  Take Profit 1: ${sig.take_profit_1:,.4f}  ({sig.tp1_pct:.1f}%)")
    console.print(f"  Take Profit 2: ${sig.take_profit_2:,.4f}")
    console.print(f"  Take Profit 3: ${sig.take_profit_3:,.4f}")
    console.print(f"  R/R Ratio:    1:{sig.rr_ratio}")
    console.print(f"[bold {color}]{'='*50}[/bold {color}]\n")

    # Model scores table
    table = Table(title="Model Scores", show_header=True)
    table.add_column("Model",      style="cyan")
    table.add_column("Score",      justify="right")
    for model, score in sig.model_scores.items():
        table.add_row(model, f"{score:.1f}%")
    console.print(table)


async def run_scan_all(timeframe: str, min_conf: float):
    """Scan all pairs and print valid signals."""
    from core.data_feed            import BinanceRestFeed, CandleBuffer
    from models.ensemble           import EnsemblePredictor
    from signals.signal_generator  import SignalGenerator, MarketScanner
    from config.settings           import ALL_PAIRS

    console.print(f"\n[bold cyan]WaveAI Pro[/bold cyan] — Scanning all pairs / {timeframe}…\n")

    ensemble  = EnsemblePredictor()
    generator = SignalGenerator(ensemble)
    buffer    = CandleBuffer()
    scanner   = MarketScanner(generator, buffer)

    top_pairs = ALL_PAIRS[:15]   # Scan top 15 pairs
    async with BinanceRestFeed() as feed:
        all_data = await feed.fetch_all_pairs(timeframe, top_pairs)
    for pair, df in all_data.items():
        buffer.seed(pair, timeframe, df)

    signals = await scanner.scan_all(top_pairs, [timeframe])
    valid   = [s for s in signals if s.confidence >= min_conf]
    valid.sort(key=lambda s: -s.confidence)

    if not valid:
        console.print("[yellow]No valid signals found above threshold.[/yellow]")
        return

    table = Table(title=f"Valid Signals ({len(valid)} found)")
    for col in ["Pair","TF","Signal","Wave","Confidence","Entry","SL","TP1","R/R"]:
        table.add_column(col, justify="center" if col not in ("Pair","TF") else "left")

    for s in valid:
        color = "green" if s.signal == "LONG" else "red"
        table.add_row(
            s.pair, s.timeframe,
            f"[{color}]{s.signal}[/{color}]",
            s.wave_current,
            f"{s.confidence:.1f}%",
            f"${s.entry_price:,.2f}",
            f"${s.stop_loss:,.2f}",
            f"${s.take_profit_1:,.2f}",
            f"1:{s.rr_ratio}",
        )
    console.print(table)


def run_server(port: int):
    """Start the FastAPI server."""
    import uvicorn
    console.print(f"\n[bold cyan]WaveAI Pro[/bold cyan] API Server starting on port {port}…")
    console.print(f"  REST:      http://localhost:{port}/docs")
    console.print(f"  WebSocket: ws://localhost:{port}/ws/signals\n")
    uvicorn.run("api.server:app", host="0.0.0.0", port=port, reload=False)


def main():
    args = parse_args()

    if args.mode == "server":
        run_server(args.port)
    elif args.mode == "scan":
        asyncio.run(run_scan(args.pair, args.timeframe))
    elif args.mode == "scan-all":
        asyncio.run(run_scan_all(args.timeframe, args.min_conf))
    else:
        console.print("[yellow]Training pipeline: see models/ directory for trainer classes.[/yellow]")


if __name__ == "__main__":
    main()
