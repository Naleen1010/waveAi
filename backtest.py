"""
WaveAI Pro — Backtester
========================
Simulates trading on historical data using WaveAI signals.
Measures win rate, profit factor, max drawdown, Sharpe ratio.

Usage:
  python backtest.py --pair BTCUSDT --tf 4h --from 2023-01-01
"""

import asyncio
import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional, Dict

import numpy as np
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.table import Table

from config.settings import SIGNAL_CONFIG
from core.data_feed import BinanceRestFeed
from models.ensemble import EnsemblePredictor
from signals.signal_generator import SignalGenerator
from signals.risk_manager import RiskManager

console = Console()


# ─── TRADE RECORD ────────────────────────────────────────────────────────────

@dataclass
class Trade:
    pair:          str
    timeframe:     str
    direction:     str
    entry_price:   float
    stop_loss:     float
    tp1:           float
    tp2:           float
    tp3:           float
    confidence:    float
    wave:          str
    entry_bar:     int
    exit_price:    float     = 0.0
    exit_bar:      int       = 0
    exit_reason:   str       = ""   # "TP1","TP2","TP3","SL","CLOSE"
    pnl_pct:       float     = 0.0
    pnl_r:         float     = 0.0  # P&L in R-multiples


# ─── BACKTESTER ──────────────────────────────────────────────────────────────

class Backtester:
    """
    Walk-forward backtester.
    For each bar from start_bar onwards:
      - Run signal generator on data up to that bar
      - If valid signal: open a trade
      - Each subsequent bar: check if SL/TP hit
    """

    def __init__(
        self,
        initial_balance: float = 10_000.0,
        fee_pct: float = 0.001,       # 0.1% per side (Binance taker)
        slippage_pct: float = 0.0005, # 0.05% slippage
    ):
        self.initial_balance = initial_balance
        self.fee             = fee_pct
        self.slip            = slippage_pct
        self.ensemble        = EnsemblePredictor()
        self.generator       = SignalGenerator(self.ensemble)
        self.risk_manager    = RiskManager(initial_balance)

    async def run(
        self,
        pair:      str,
        timeframe: str,
        df:        pd.DataFrame,
        start_bar: int = 100,
        min_conf:  float = 60.0,
    ) -> Dict:
        """
        Run backtest and return performance metrics.
        """
        trades:   List[Trade] = []
        balance   = self.initial_balance
        equity    = [balance]
        open_trade: Optional[Trade] = None

        closes = df["close"].values
        highs  = df["high"].values
        lows   = df["low"].values

        for bar in range(start_bar, len(df) - 1):
            current_close = closes[bar]
            next_high     = highs[bar + 1]
            next_low      = lows[bar + 1]

            # ── Manage open trade ─────────────────────────────────────────────
            if open_trade is not None:
                t = open_trade
                risk = abs(t.entry_price - t.stop_loss)

                if t.direction == "LONG":
                    # Stop loss hit?
                    if next_low <= t.stop_loss:
                        exit_px = t.stop_loss * (1 - self.slip)
                        pnl_pct = (exit_px - t.entry_price) / t.entry_price
                        t.exit_price, t.exit_bar, t.exit_reason = exit_px, bar+1, "SL"
                        t.pnl_pct = pnl_pct
                        t.pnl_r   = -1.0
                        balance  *= (1 + pnl_pct * 0.02)  # 2% risk
                        trades.append(t)
                        open_trade = None
                    # TP3 hit?
                    elif next_high >= t.tp3:
                        exit_px = t.tp3 * (1 - self.slip)
                        pnl_pct = (exit_px - t.entry_price) / t.entry_price
                        t.exit_price, t.exit_bar, t.exit_reason = exit_px, bar+1, "TP3"
                        t.pnl_pct = pnl_pct
                        t.pnl_r   = pnl_pct / max(risk/t.entry_price, 1e-9)
                        balance  *= (1 + pnl_pct * 0.02)
                        trades.append(t)
                        open_trade = None
                    # TP1 hit?
                    elif next_high >= t.tp1:
                        exit_px = t.tp2 * (1 - self.slip)  # Exit at TP2 target
                        pnl_pct = (exit_px - t.entry_price) / t.entry_price
                        t.exit_price, t.exit_bar, t.exit_reason = exit_px, bar+1, "TP2"
                        t.pnl_pct = pnl_pct
                        t.pnl_r   = pnl_pct / max(risk/t.entry_price, 1e-9)
                        balance  *= (1 + pnl_pct * 0.02)
                        trades.append(t)
                        open_trade = None

                else:  # SHORT
                    if next_high >= t.stop_loss:
                        exit_px = t.stop_loss * (1 + self.slip)
                        pnl_pct = (t.entry_price - exit_px) / t.entry_price
                        t.exit_price, t.exit_bar, t.exit_reason = exit_px, bar+1, "SL"
                        t.pnl_pct = pnl_pct
                        t.pnl_r   = -1.0
                        balance  *= (1 + pnl_pct * 0.02)
                        trades.append(t)
                        open_trade = None
                    elif next_low <= t.tp3:
                        exit_px = t.tp3 * (1 + self.slip)
                        pnl_pct = (t.entry_price - exit_px) / t.entry_price
                        t.exit_price, t.exit_bar, t.exit_reason = exit_px, bar+1, "TP3"
                        t.pnl_pct = pnl_pct
                        t.pnl_r   = pnl_pct / max(risk/t.entry_price, 1e-9)
                        balance  *= (1 + pnl_pct * 0.02)
                        trades.append(t)
                        open_trade = None

                equity.append(balance)
                continue

            # ── Check for new signal ──────────────────────────────────────────
            if bar % 4 != 0:   # Only check every 4 bars for speed
                equity.append(balance)
                continue

            window = df.iloc[:bar + 1]
            sig    = self.generator.generate(window, pair, timeframe)

            if sig.signal_valid and sig.confidence >= min_conf:
                entry = current_close * (1 + self.slip if sig.signal == "LONG" else -self.slip)
                open_trade = Trade(
                    pair        = pair,
                    timeframe   = timeframe,
                    direction   = sig.signal,
                    entry_price = entry,
                    stop_loss   = sig.stop_loss,
                    tp1         = sig.take_profit_1,
                    tp2         = sig.take_profit_2,
                    tp3         = sig.take_profit_3,
                    confidence  = sig.confidence,
                    wave        = sig.wave_current,
                    entry_bar   = bar,
                )

            equity.append(balance)

        # Close any remaining open trade at last price
        if open_trade:
            t = open_trade
            exit_px = closes[-1]
            pnl_pct = (exit_px - t.entry_price) / t.entry_price
            if t.direction == "SHORT":
                pnl_pct = -pnl_pct
            t.exit_price, t.exit_reason, t.pnl_pct = exit_px, "CLOSE", pnl_pct
            trades.append(t)

        return self._compute_metrics(trades, equity, pair, timeframe)

    # ── Metrics ───────────────────────────────────────────────────────────────

    def _compute_metrics(
        self,
        trades: List[Trade],
        equity: List[float],
        pair:   str,
        tf:     str,
    ) -> Dict:
        if not trades:
            return {"pair": pair, "timeframe": tf, "trades": 0}

        n_total = len(trades)
        n_wins  = sum(1 for t in trades if t.pnl_pct > 0)
        n_loss  = n_total - n_wins

        win_pnl  = [t.pnl_pct for t in trades if t.pnl_pct > 0]
        loss_pnl = [abs(t.pnl_pct) for t in trades if t.pnl_pct <= 0]

        avg_win  = np.mean(win_pnl)  if win_pnl  else 0.0
        avg_loss = np.mean(loss_pnl) if loss_pnl else 0.0
        pf       = (avg_win * n_wins) / max(avg_loss * n_loss, 1e-9)

        equity_arr = np.array(equity)
        peak       = np.maximum.accumulate(equity_arr)
        drawdown   = (equity_arr - peak) / peak
        max_dd     = float(drawdown.min())

        # Sharpe (simplified, annualised)
        rets = np.diff(equity_arr) / equity_arr[:-1]
        sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(252 * 6))  # 4H

        final_balance = equity[-1]
        total_return  = (final_balance - self.initial_balance) / self.initial_balance

        # Print summary
        table = Table(title=f"Backtest: {pair} / {tf}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value",  justify="right", style="bold")

        rows = [
            ("Total Trades",      str(n_total)),
            ("Win Rate",          f"{n_wins/n_total:.1%}"),
            ("Avg Win",           f"{avg_win:.2%}"),
            ("Avg Loss",          f"{avg_loss:.2%}"),
            ("Profit Factor",     f"{pf:.2f}"),
            ("Sharpe Ratio",      f"{sharpe:.2f}"),
            ("Max Drawdown",      f"{max_dd:.1%}"),
            ("Total Return",      f"{total_return:.1%}"),
            ("Final Balance",     f"${final_balance:,.2f}"),
        ]
        for k, v in rows:
            color = "green" if k == "Total Return" and total_return > 0 else "white"
            table.add_row(k, f"[{color}]{v}[/{color}]")
        console.print(table)

        return {
            "pair": pair, "timeframe": tf,
            "trades": n_total, "win_rate": n_wins/n_total,
            "profit_factor": pf, "sharpe": sharpe,
            "max_drawdown": max_dd, "total_return": total_return,
            "final_balance": final_balance,
        }


# ─── CLI ─────────────────────────────────────────────────────────────────────

async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair",     default="BTCUSDT")
    p.add_argument("--tf",       default="4h")
    p.add_argument("--limit",    type=int, default=500)
    p.add_argument("--min-conf", type=float, default=60.0)
    p.add_argument("--balance",  type=float, default=10000.0)
    args = p.parse_args()

    async with BinanceRestFeed() as feed:
        df = await feed.fetch_ohlcv(args.pair, args.tf, limit=args.limit)

    if df.empty:
        console.print(f"[red]No data for {args.pair}/{args.tf}[/red]")
        return

    bt = Backtester(initial_balance=args.balance)
    results = await bt.run(
        args.pair, args.tf, df,
        start_bar=100,
        min_conf=args.min_conf,
    )

if __name__ == "__main__":
    asyncio.run(main())
