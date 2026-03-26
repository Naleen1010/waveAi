"""
WaveAI Pro — Fibonacci Calculator
Computes retracement levels, extension targets, and checks if price
is in a "Fibonacci zone" — a key input for the ML models.
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
from config.settings import FIB_RETRACEMENTS, FIB_EXTENSIONS, WAVE_TARGETS


class FibonacciCalculator:
    """
    Stateless utility — all methods are static/pure functions.
    Uses the standard Fibonacci ratios from Elliott Wave theory.
    """

    TOLERANCE = 0.005   # 0.5% tolerance band around each Fib level

    # ── Retracements ─────────────────────────────────────────────────────────

    @staticmethod
    def retracement_levels(
        swing_high: float,
        swing_low: float,
    ) -> Dict[float, float]:
        """
        Given a swing high and low, return a dict of {ratio: price_level}
        for all standard Fibonacci retracement ratios.
        """
        diff = swing_high - swing_low
        return {
            ratio: swing_high - ratio * diff
            for ratio in FIB_RETRACEMENTS
        }

    @staticmethod
    def extension_levels(
        swing_start: float,
        swing_end:   float,
        retracement: float,
    ) -> Dict[float, float]:
        """
        Project Fibonacci extensions from a completed Wave (start→end)
        anchored at a retracement point.
        Used to project Wave 3, Wave 5, and Wave C targets.

        Args:
            swing_start:   Start of the measured wave (e.g. Wave 1 start)
            swing_end:     End of the measured wave   (e.g. Wave 1 end)
            retracement:   End of correction           (e.g. Wave 2 low)
        """
        wave_len = abs(swing_end - swing_start)
        direction = 1 if swing_end > swing_start else -1
        return {
            ratio: retracement + direction * ratio * wave_len
            for ratio in FIB_EXTENSIONS
        }

    # ── Wave-specific projections ─────────────────────────────────────────────

    @classmethod
    def wave3_targets(
        cls,
        w1_start: float,
        w1_end:   float,
        w2_end:   float,
    ) -> Dict[str, float]:
        """
        Project Wave 3 targets as multiples of Wave 1 length from Wave 2 end.
        """
        w1_len    = abs(w1_end - w1_start)
        direction = 1 if w1_end > w1_start else -1
        return {
            "1.000x": w2_end + direction * 1.000 * w1_len,
            "1.618x": w2_end + direction * 1.618 * w1_len,
            "2.000x": w2_end + direction * 2.000 * w1_len,
            "2.618x": w2_end + direction * 2.618 * w1_len,
        }

    @classmethod
    def wave5_targets(
        cls,
        w1_start: float,
        w3_end:   float,
        w4_end:   float,
    ) -> Dict[str, float]:
        """
        Project Wave 5 targets. Wave 5 is often equal to Wave 1 OR 0.618×
        the net distance of Waves 1+3.
        """
        direction = 1 if w3_end > w1_start else -1
        net_w1_w3 = abs(w3_end - w1_start)
        return {
            "0.382x_net": w4_end + direction * 0.382 * net_w1_w3,
            "0.618x_net": w4_end + direction * 0.618 * net_w1_w3,
            "1.000x_net": w4_end + direction * 1.000 * net_w1_w3,
        }

    @classmethod
    def waveC_targets(
        cls,
        wA_start: float,
        wA_end:   float,
        wB_end:   float,
    ) -> Dict[str, float]:
        """
        Project Wave C targets from Wave B end.
        """
        wA_len    = abs(wA_end - wA_start)
        direction = 1 if wA_end < wA_start else -1  # C continues A direction
        return {
            "0.618x_A": wB_end + direction * 0.618 * wA_len,
            "1.000x_A": wB_end + direction * 1.000 * wA_len,
            "1.618x_A": wB_end + direction * 1.618 * wA_len,
        }

    # ── Zone detection ────────────────────────────────────────────────────────

    @classmethod
    def nearest_fib_level(
        cls,
        price:      float,
        swing_high: float,
        swing_low:  float,
    ) -> Optional[Tuple[float, float]]:
        """
        Return (ratio, level) of the nearest Fibonacci retracement level
        to `price`, or None if price is not within tolerance of any level.
        """
        levels = cls.retracement_levels(swing_high, swing_low)
        diff   = swing_high - swing_low
        if diff == 0:
            return None

        best_ratio, best_price, best_dist = None, None, float("inf")
        for ratio, lvl in levels.items():
            dist = abs(price - lvl) / diff
            if dist < best_dist:
                best_dist  = dist
                best_ratio = ratio
                best_price = lvl

        if best_dist <= cls.TOLERANCE:
            return (best_ratio, best_price)
        return None

    @classmethod
    def in_fib_zone(
        cls,
        price:      float,
        swing_high: float,
        swing_low:  float,
    ) -> bool:
        """Returns True if price is within tolerance of any Fibonacci level."""
        return cls.nearest_fib_level(price, swing_high, swing_low) is not None

    # ── Wave validation helpers ───────────────────────────────────────────────

    @staticmethod
    def retrace_ratio(
        wave_start: float,
        wave_end:   float,
        retrace:    float,
    ) -> float:
        """
        Compute what fraction of a wave has been retraced.
        retrace_ratio(100, 150, 131) → 0.382  (38.2% retraced)
        """
        wave_len = abs(wave_end - wave_start)
        if wave_len == 0:
            return 0.0
        retraced = abs(retrace - wave_end)
        return retraced / wave_len

    @staticmethod
    def extension_ratio(
        wave1_len: float,
        wave3_len: float,
    ) -> float:
        """
        How many times longer is Wave 3 relative to Wave 1?
        extension_ratio(100, 162) → 1.618
        """
        if wave1_len == 0:
            return 0.0
        return wave3_len / wave1_len

    # ── Stop loss / TP placement ──────────────────────────────────────────────

    @classmethod
    def sl_tp_from_wave(
        cls,
        entry:      float,
        wave_start: float,  # Wave 1 start (for invalidation stop)
        wave_end:   float,  # Wave 1 end
        retrace:    float,  # Wave 2 end (entry zone)
        direction:  int,    # +1 = long, -1 = short
        w3_targets: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """
        Derive SL/TP levels from wave structure.
        - Stop Loss: just beyond Wave 1 origin (invalidation)
        - TP1: Wave 3 at 1.0× Wave 1
        - TP2: Wave 3 at 1.618× Wave 1
        - TP3: Wave 3 at 2.618× Wave 1  (or Wave 5 target)
        """
        w1_len = abs(wave_end - wave_start)
        sl_buffer = 0.002 * abs(entry)   # 0.2% buffer past invalidation

        if direction == 1:   # LONG
            stop_loss = wave_start - sl_buffer
            tp1 = retrace + 1.000 * w1_len
            tp2 = retrace + 1.618 * w1_len
            tp3 = retrace + 2.618 * w1_len
        else:                # SHORT
            stop_loss = wave_start + sl_buffer
            tp1 = retrace - 1.000 * w1_len
            tp2 = retrace - 1.618 * w1_len
            tp3 = retrace - 2.618 * w1_len

        if w3_targets:
            # Override with projected targets if available
            vals = list(w3_targets.values())
            if len(vals) >= 3:
                tp1, tp2, tp3 = vals[0], vals[1], vals[2]

        rr1 = abs(tp1 - entry) / max(abs(entry - stop_loss), 1e-9)
        rr2 = abs(tp2 - entry) / max(abs(entry - stop_loss), 1e-9)
        rr3 = abs(tp3 - entry) / max(abs(entry - stop_loss), 1e-9)

        return {
            "stop_loss":  round(stop_loss, 8),
            "tp1":        round(tp1, 8),
            "tp2":        round(tp2, 8),
            "tp3":        round(tp3, 8),
            "rr_tp1":     round(rr1, 2),
            "rr_tp2":     round(rr2, 2),
            "rr_tp3":     round(rr3, 2),
        }
