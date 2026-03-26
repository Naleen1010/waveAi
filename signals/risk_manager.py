"""
WaveAI Pro — Risk Manager
===========================
Position sizing, portfolio-level risk controls, and trade management.
Operates AFTER the signal generator to decide HOW MUCH to trade.

Risk rules:
  - Max 2% account risk per trade (Kelly-adjusted)
  - Max 5 concurrent open positions
  - Skip if correlated pair already open (correlation > 0.7)
  - Trailing stop after TP1 is hit
  - Scale-out: 33% at TP1, 33% at TP2, 34% at TP3
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
from loguru import logger

from config.settings import RISK_CONFIG, SIGNAL_CONFIG


# ─── POSITION DATACLASS ───────────────────────────────────────────────────────

@dataclass
class PositionSize:
    pair:             str
    direction:        str
    entry_price:      float
    stop_loss:        float
    take_profit_1:    float
    take_profit_2:    float
    take_profit_3:    float
    position_size_usd:    float   # Total position size in USDT
    risk_amount_usd:      float   # Amount at risk (2% of account)
    contracts:            float   # Number of coins/contracts
    leverage:             int     # Leverage multiplier
    exit_plan: Dict           # Partial exit quantities


# ─── CORRELATION MATRIX ───────────────────────────────────────────────────────

# Pre-computed high-correlation pairs (from 90-day rolling correlation)
# If a pair from the same group is already open, skip the new signal
CORRELATION_GROUPS = [
    {"BTCUSDT", "ETHUSDT"},                          # BTC/ETH often correlated
    {"SOLUSDT", "AVAXUSDT", "NEARUSDT"},             # L1 competitors
    {"MATICUSDT", "OPUSDT", "ARBUSDT"},              # L2 tokens
    {"SANDUSDT", "MANAUSDT", "AXSUSDT", "GALAUSDT"}, # Gaming/Metaverse
    {"AAVEUSDT", "UNIUSDT", "LINKUSDT"},             # DeFi tokens
]


# ─── RISK MANAGER ─────────────────────────────────────────────────────────────

class RiskManager:
    """
    Computes position sizes and enforces portfolio risk rules.
    """

    def __init__(
        self,
        account_size_usd:  float = 10_000.0,
        max_leverage:      int   = 3,
        risk_per_trade:    float = RISK_CONFIG["max_risk_per_trade"],
        max_positions:     int   = RISK_CONFIG["max_open_positions"],
    ):
        self.account_size    = account_size_usd
        self.max_leverage    = max_leverage
        self.risk_per_trade  = risk_per_trade
        self.max_positions   = max_positions
        self.open_positions: List[str] = []   # List of currently open pair names

    # ── Position sizing ───────────────────────────────────────────────────────

    def size_position(
        self,
        pair:        str,
        direction:   str,
        entry:       float,
        stop_loss:   float,
        tp1:         float,
        tp2:         float,
        tp3:         float,
        confidence:  float,   # 0–100
        rr_ratio:    float,
    ) -> Optional[PositionSize]:
        """
        Compute the position size using fixed fractional risk (2% rule).
        Scales position down when confidence is below 80%.
        """

        # ── Portfolio checks ─────────────────────────────────────────────────
        if not self._can_open(pair):
            logger.info(f"Position blocked for {pair}: max positions or correlation")
            return None

        # ── Risk amount ───────────────────────────────────────────────────────
        # Scale risk by confidence: full 2% at >=80%, down to 1% at 60%
        conf_scalar  = np.clip((confidence - 60) / 20, 0.5, 1.0)
        risk_amount  = self.account_size * self.risk_per_trade * conf_scalar

        # ── Stop distance ─────────────────────────────────────────────────────
        sl_distance_pct = abs(entry - stop_loss) / entry
        if sl_distance_pct <= 0:
            return None

        # ── Position size (no leverage) ───────────────────────────────────────
        # position_usd = risk_amount / sl_distance_pct
        position_usd = risk_amount / sl_distance_pct

        # ── Leverage (conservative: max 3×, cap at account size × max_leverage)
        leverage = min(
            self.max_leverage,
            int(self.account_size * self.max_leverage / max(position_usd, 1))
        )
        leverage = max(leverage, 1)

        # Cap position at account × leverage
        position_usd = min(position_usd, self.account_size * leverage)

        # Contracts (coins)
        contracts = position_usd / entry

        # ── Kelly scaling (optional enhancement) ──────────────────────────────
        # Partial Kelly: f = (edge / odds) × 0.5 where edge = win_rate - loss_rate
        # Using confidence as a proxy for win rate
        win_rate = confidence / 100
        loss_rate = 1 - win_rate
        if rr_ratio > 0 and win_rate > 0.5:
            kelly = (win_rate - loss_rate / rr_ratio) * 0.5  # Half-Kelly
            kelly = max(0.01, min(kelly, self.risk_per_trade * 2))
            kelly_position = self.account_size * kelly / sl_distance_pct
            # Use the more conservative of the two
            position_usd = min(position_usd, kelly_position)
            contracts    = position_usd / entry

        # ── Exit plan: scale out at each TP level ────────────────────────────
        tp_exits = SIGNAL_CONFIG["tp_partial_exit"]
        exit_plan = {
            "tp1": {
                "price": tp1,
                "contracts_to_close": round(contracts * tp_exits["tp1_pct"], 8),
                "pct": tp_exits["tp1_pct"],
            },
            "tp2": {
                "price": tp2,
                "contracts_to_close": round(contracts * tp_exits["tp2_pct"], 8),
                "pct": tp_exits["tp2_pct"],
            },
            "tp3": {
                "price": tp3,
                "contracts_to_close": round(contracts * tp_exits["tp3_pct"], 8),
                "pct": tp_exits["tp3_pct"],
            },
        }

        return PositionSize(
            pair              = pair,
            direction         = direction,
            entry_price       = round(entry, 8),
            stop_loss         = round(stop_loss, 8),
            take_profit_1     = round(tp1, 8),
            take_profit_2     = round(tp2, 8),
            take_profit_3     = round(tp3, 8),
            position_size_usd = round(position_usd, 2),
            risk_amount_usd   = round(risk_amount * conf_scalar, 2),
            contracts         = round(contracts, 8),
            leverage          = leverage,
            exit_plan         = exit_plan,
        )

    # ── Trailing stop calculation ─────────────────────────────────────────────

    @staticmethod
    def trailing_stop(
        current_price: float,
        direction:     str,
        atr_14:        float,
        atr_multiplier: float = SIGNAL_CONFIG["trailing_stop_atr_mult"],
    ) -> float:
        """
        Calculate trailing stop price using ATR.
        Activates after TP1 is reached — move stop to breakeven then trail.
        """
        trail = atr_multiplier * atr_14
        if direction == "LONG":
            return round(current_price - trail, 8)
        else:
            return round(current_price + trail, 8)

    @staticmethod
    def breakeven_stop(
        entry: float,
        direction: str,
        fee_pct: float = 0.001,   # 0.1% per side
    ) -> float:
        """Move stop to entry + fees (breakeven) after TP1 is hit."""
        buffer = entry * fee_pct * 2
        if direction == "LONG":
            return round(entry + buffer, 8)
        else:
            return round(entry - buffer, 8)

    # ── Portfolio management ──────────────────────────────────────────────────

    def _can_open(self, pair: str) -> bool:
        """Check max positions and correlation rules."""
        if len(self.open_positions) >= self.max_positions:
            return False
        # Correlation check
        for group in CORRELATION_GROUPS:
            if pair in group:
                if any(p in group for p in self.open_positions):
                    logger.info(f"Skipping {pair}: correlated pair already open")
                    return False
        return True

    def register_open(self, pair: str):
        if pair not in self.open_positions:
            self.open_positions.append(pair)

    def register_close(self, pair: str):
        if pair in self.open_positions:
            self.open_positions.remove(pair)

    # ── Account summary ───────────────────────────────────────────────────────

    def summary(self) -> Dict:
        return {
            "account_size_usd":  self.account_size,
            "max_risk_per_trade": f"{self.risk_per_trade*100:.0f}%",
            "max_positions":     self.max_positions,
            "open_positions":    self.open_positions,
            "available_slots":   self.max_positions - len(self.open_positions),
            "max_leverage":      self.max_leverage,
        }
