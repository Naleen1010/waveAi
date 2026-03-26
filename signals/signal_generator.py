"""
WaveAI Pro — Signal Generator
================================
Orchestrates the full pipeline:
  Data → Indicators → Elliott Wave Engine → Ensemble Model
  → SL/TP Levels → Risk Filter → Final Signal

Supports ALL pairs and ALL timeframes simultaneously.
"""

import asyncio
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger

from config.settings    import (
    ALL_PAIRS, TIMEFRAMES, SIGNAL_CONFIG, RISK_CONFIG, FEATURE_COLUMNS
)
from core.elliott_wave  import ElliottWaveEngine, WavePhase
from core.fibonacci     import FibonacciCalculator as Fib
from models.ensemble    import EnsemblePredictor
from utils.indicators   import IndicatorEngine
from models.xgboost_model import build_xgb_features


# ─── SIGNAL DATACLASS ────────────────────────────────────────────────────────

@dataclass
class TradingSignal:
    # Identity
    pair:          str
    timeframe:     str
    timestamp:     str

    # Signal
    signal:        str          # LONG | SHORT | NEUTRAL
    entry_price:   float

    # Levels
    stop_loss:     float
    take_profit_1: float
    take_profit_2: float
    take_profit_3: float

    # Confidence
    confidence:    float        # 0–100
    model_scores:  Dict         = field(default_factory=dict)

    # Elliott Wave
    wave_current:  str          = "?"
    wave_phase:    str          = "unknown"
    wave_labels:   Dict         = field(default_factory=dict)
    fib_levels:    Dict         = field(default_factory=dict)

    # Risk metrics
    rr_ratio:      float        = 0.0
    sl_pct:        float        = 0.0
    tp1_pct:       float        = 0.0

    # Meta
    signal_valid:  bool         = False
    invalidation:  Optional[float] = None

    def to_dict(self) -> Dict:
        return asdict(self)


# ─── SIGNAL GENERATOR ────────────────────────────────────────────────────────

class SignalGenerator:
    """
    Main signal generation pipeline.
    Call generate(df, pair, timeframe) to produce a TradingSignal.
    """

    def __init__(self, ensemble: Optional[EnsemblePredictor] = None):
        self.ensemble    = ensemble or EnsemblePredictor()
        self._ew_engines: Dict[str, ElliottWaveEngine] = {}

    def _get_ew_engine(self, timeframe: str) -> ElliottWaveEngine:
        if timeframe not in self._ew_engines:
            self._ew_engines[timeframe] = ElliottWaveEngine(timeframe)
        return self._ew_engines[timeframe]

    # ── Main pipeline ─────────────────────────────────────────────────────────

    def generate(
        self,
        df:        pd.DataFrame,
        pair:      str,
        timeframe: str,
    ) -> TradingSignal:
        """
        Full signal generation for one (pair, timeframe).
        """
        now = datetime.now(timezone.utc).isoformat()

        if df is None or len(df) < 60:
            return self._neutral_signal(pair, timeframe, now,
                                        df["close"].iloc[-1] if df is not None and len(df) > 0 else 0.0)

        # ── Step 1: Build technical indicators ───────────────────────────────
        df_feat = IndicatorEngine.build_features(df)
        if len(df_feat) < 60:
            return self._neutral_signal(pair, timeframe, now, df["close"].iloc[-1])

        current_price = float(df_feat["close"].iloc[-1])

        # ── Step 2: Elliott Wave analysis ─────────────────────────────────────
        ew   = self._get_ew_engine(timeframe)
        wave_count = ew.analyze(df_feat)

        # ── Step 3: Build model input features ───────────────────────────────
        seq_features, flat_features = self._build_model_inputs(
            df_feat, wave_count
        )

        # ── Step 4: Ensemble prediction ───────────────────────────────────────
        pred = self.ensemble.predict(
            seq_features,
            flat_features,
            elliott_confidence=wave_count.confidence,
        )

        # ── Step 5: Resolve direction ─────────────────────────────────────────
        # Ensemble model direction + Elliott Wave phase must agree
        direction = self._resolve_direction(pred, wave_count)

        # ── Step 6: Compute SL / TP ───────────────────────────────────────────
        levels = self._compute_levels(current_price, direction, wave_count, df_feat)
        if levels is None:
            return self._neutral_signal(pair, timeframe, now, current_price)

        # ── Step 7: Risk filter ───────────────────────────────────────────────
        rr = abs(levels["tp1"] - current_price) / max(abs(current_price - levels["sl"]), 1e-9)
        sl_pct = abs(current_price - levels["sl"]) / current_price

        if rr < SIGNAL_CONFIG["min_rr_ratio"] or sl_pct > SIGNAL_CONFIG["max_sl_pct"]:
            direction = "NEUTRAL"
            pred["signal_valid"] = False

        # ── Step 8: Build TradingSignal ───────────────────────────────────────
        tp1_pct = (levels["tp1"] - current_price) / current_price * (1 if direction == "LONG" else -1)

        sig = TradingSignal(
            pair          = pair,
            timeframe     = timeframe,
            timestamp     = now,
            signal        = direction,
            entry_price   = round(current_price, 8),
            stop_loss     = round(levels["sl"],  8),
            take_profit_1 = round(levels["tp1"], 8),
            take_profit_2 = round(levels["tp2"], 8),
            take_profit_3 = round(levels["tp3"], 8),
            confidence    = pred["confidence"],
            model_scores  = pred.get("model_scores", {}),
            wave_current  = wave_count.current_wave,
            wave_phase    = wave_count.phase.name.lower(),
            wave_labels   = wave_count.wave_labels_prices,
            fib_levels    = {str(k): round(v, 8) for k, v in wave_count.fib_levels.items()},
            rr_ratio      = round(rr, 2),
            sl_pct        = round(sl_pct * 100, 2),
            tp1_pct       = round(tp1_pct * 100, 2),
            signal_valid  = pred["signal_valid"] and direction != "NEUTRAL",
            invalidation  = wave_count.invalidation_level,
        )
        return sig

    # ── Feature preparation ───────────────────────────────────────────────────

    def _build_model_inputs(
        self,
        df_feat:    pd.DataFrame,
        wave_count,
    ):
        """Prepare (seq_features, flat_features) for the Ensemble."""
        # Sequence features for CNN+LSTM / Transformer
        seq_cols = [c for c in FEATURE_COLUMNS if c not in
                    ("wave_phase","wave_confidence","fib_zone","pivot_high","pivot_low")
                    and c in df_feat.columns]

        seq_data = IndicatorEngine.normalise_sequence(df_feat, seq_cols, seq_len=60)
        seq_features = seq_data[0]   # (60, n_features)

        # Flat features for XGBoost — inject Elliott Wave features
        n = len(df_feat)
        wave_phase_series = pd.Series(
            [float(wave_count.current_wave_idx)] * n,
            index=df_feat.index
        )
        wave_conf_series  = pd.Series(
            [wave_count.confidence] * n,
            index=df_feat.index
        )
        fib_zone_series   = pd.Series(
            [self._in_fib_zone(df_feat, wave_count)] * n,
            index=df_feat.index
        )
        flat_df = build_xgb_features(df_feat, wave_phase_series,
                                      wave_conf_series, fib_zone_series)
        flat_features = flat_df.iloc[[-1]].values   # (1, n_xgb_features)

        return seq_features, flat_features

    @staticmethod
    def _in_fib_zone(df: pd.DataFrame, wave_count) -> float:
        price = df["close"].iloc[-1]
        high  = df["high"].iloc[-20:].max()
        low   = df["low"].iloc[-20:].min()
        return float(Fib.in_fib_zone(price, high, low))

    # ── Direction resolution ──────────────────────────────────────────────────

    @staticmethod
    def _resolve_direction(pred: Dict, wave_count) -> str:
        """
        Combine model direction with Elliott Wave phase logic.
        Certain wave positions strongly imply direction.
        """
        model_dir = pred.get("direction", "NEUTRAL")
        ew_signal = wave_count.signal    # LONG | SHORT from rule engine

        # Wave 3 and Wave 5 in impulse → high-conviction
        if wave_count.phase == WavePhase.IMPULSE:
            if wave_count.current_wave in ("3", "5"):
                # Model must agree with Elliott signal
                if model_dir == ew_signal:
                    return model_dir
                # If disagree on high-conviction wave, trust Elliott
                return ew_signal

        # For wave 2 / wave 4 (corrective within impulse) — skip signal
        if wave_count.current_wave in ("2", "4"):
            return "NEUTRAL"

        # Default: use model direction
        return model_dir

    # ── Level computation ─────────────────────────────────────────────────────

    @staticmethod
    def _compute_levels(
        current_price: float,
        direction:     str,
        wave_count,
        df:            pd.DataFrame,
    ) -> Optional[Dict]:
        """Compute SL and TP levels from the wave structure."""
        if direction == "NEUTRAL":
            return None

        prices = wave_count.wave_labels_prices
        dir_int = 1 if direction == "LONG" else -1

        # Prefer wave-structure-based levels if available
        if "1" in prices and "2" in prices:
            w1_start = prices.get("1", current_price)
            w1_end   = prices.get("2", current_price)   # Wave 1 end = Wave 2 start
            w2_end   = prices.get("3", current_price)   # Wave 2 end

            levels = Fib.sl_tp_from_wave(
                entry      = current_price,
                wave_start = w1_start,
                wave_end   = w1_end,
                retrace    = w2_end,
                direction  = dir_int,
            )
            return {
                "sl":  levels["stop_loss"],
                "tp1": levels["tp1"],
                "tp2": levels["tp2"],
                "tp3": levels["tp3"],
            }

        # Fallback: ATR-based levels
        atr = df["atr_14"].iloc[-1] if "atr_14" in df.columns else current_price * 0.02
        sl  = current_price - dir_int * 2.0 * atr
        tp1 = current_price + dir_int * 1.5 * atr
        tp2 = current_price + dir_int * 2.5 * atr
        tp3 = current_price + dir_int * 4.0 * atr
        return {"sl": sl, "tp1": tp1, "tp2": tp2, "tp3": tp3}

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _neutral_signal(
        pair:      str,
        timeframe: str,
        timestamp: str,
        price:     float,
    ) -> TradingSignal:
        return TradingSignal(
            pair=pair, timeframe=timeframe, timestamp=timestamp,
            signal="NEUTRAL", entry_price=price,
            stop_loss=0.0, take_profit_1=0.0,
            take_profit_2=0.0, take_profit_3=0.0,
            confidence=0.0,
        )


# ─── MULTI-PAIR SCANNER ───────────────────────────────────────────────────────

class MarketScanner:
    """
    Scans ALL pairs across ALL timeframes and returns all valid signals.
    Designed to run on a background loop.
    """

    def __init__(self, generator: SignalGenerator, candle_buffer):
        self.generator = generator
        self.buffer    = candle_buffer

    async def scan_all(
        self,
        pairs:      Optional[List[str]] = None,
        timeframes: Optional[List[str]] = None,
    ) -> List[TradingSignal]:
        """
        Returns all valid signals from the scan.
        Runs pair-timeframe combinations concurrently.
        """
        pairs_to_scan = pairs or ALL_PAIRS
        tfs_to_scan   = timeframes or list(TIMEFRAMES.keys())
        valid_signals: List[TradingSignal] = []

        for pair in pairs_to_scan:
            for tf in tfs_to_scan:
                df = self.buffer.get(pair, tf)
                if df is None or len(df) < 60:
                    continue
                try:
                    sig = self.generator.generate(df, pair, tf)
                    if sig.signal_valid:
                        valid_signals.append(sig)
                        logger.info(
                            f"✅ Signal: {sig.signal:5s} {pair:10s} {tf:4s} "
                            f"conf={sig.confidence:.1f}% RR={sig.rr_ratio}"
                        )
                except Exception as e:
                    logger.error(f"Signal error {pair}/{tf}: {e}")

            await asyncio.sleep(0)   # Yield control to event loop

        logger.info(f"Scan complete: {len(valid_signals)} valid signals")
        return valid_signals
