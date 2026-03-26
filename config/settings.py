"""
WaveAI Pro — Global Configuration
All pairs, timeframes, model thresholds, and Elliott Wave rules.
"""

from dataclasses import dataclass, field
from typing import Dict, List

# ─── EXCHANGE ────────────────────────────────────────────────────────────────

EXCHANGE = "binance"
BASE_URL  = "https://api.binance.com"
WS_URL    = "wss://stream.binance.com:9443/ws"

# ─── ALL SUPPORTED PAIRS ─────────────────────────────────────────────────────

ALL_PAIRS: List[str] = [
    # Majors
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT",
    # Large caps
    "ADAUSDT", "DOGEUSDT", "AVAXUSDT", "DOTUSDT", "LINKUSDT",
    "MATICUSDT", "LTCUSDT", "UNIUSDT", "ATOMUSDT", "XLMUSDT",
    # Mid caps
    "AAVEUSDT", "ALGOUSDT", "FILUSDT", "NEARUSDT", "FTMUSDT",
    "SANDUSDT", "MANAUSDT", "AXSUSDT", "GALAUSDT", "APEUSDT",
    "OPUSDT", "ARBUSDT", "INJUSDT", "SUIUSDT", "SEIUSDT",
    # Additional
    "TRXUSDT", "VETUSDT", "ICPUSDT", "HBARUSDT", "QNTUSDT",
]

# ─── TIMEFRAMES ──────────────────────────────────────────────────────────────

TIMEFRAMES: Dict[str, Dict] = {
    # Scalping
    "1m":  {"label": "1 Minute",  "category": "scalping",   "candles": 300, "min_waves": 5},
    "5m":  {"label": "5 Minute",  "category": "scalping",   "candles": 300, "min_waves": 5},
    # Day trading
    "15m": {"label": "15 Minute", "category": "day_trading","candles": 200, "min_waves": 5},
    "1h":  {"label": "1 Hour",    "category": "day_trading","candles": 200, "min_waves": 5},
    # Swing
    "4h":  {"label": "4 Hour",    "category": "swing",      "candles": 150, "min_waves": 5},
    "1d":  {"label": "Daily",     "category": "swing",      "candles": 120, "min_waves": 5},
    # Position
    "1w":  {"label": "Weekly",    "category": "position",   "candles":  80, "min_waves": 5},
}

# ─── ELLIOTT WAVE RULES ──────────────────────────────────────────────────────

ELLIOTT_RULES = {
    # Impulse wave rules (must ALL be true)
    "impulse": {
        "wave2_retrace_min": 0.236,   # Wave 2 retraces at least 23.6% of Wave 1
        "wave2_retrace_max": 0.786,   # Wave 2 retraces at most 78.6% of Wave 1
        "wave3_min_ratio":   1.0,     # Wave 3 must be longer than Wave 1
        "wave3_not_shortest": True,   # Wave 3 can NEVER be shortest impulse wave
        "wave4_no_overlap":   True,   # Wave 4 price cannot overlap Wave 1 territory
        "wave4_retrace_min":  0.236,
        "wave4_retrace_max":  0.500,
        "wave5_min_ratio":    0.618,  # Wave 5 >= 0.618 of Wave 1 (or 1.0 in extension)
    },
    # Corrective wave guidelines (ABC)
    "corrective": {
        "waveA_min_retrace":  0.382,
        "waveB_max_retrace":  0.786,  # B should not exceed start of A
        "waveC_min_ratio":    0.618,  # C >= 0.618 of A
        "waveC_typical":      1.0,    # C = A (most common)
    },
}

# ─── FIBONACCI LEVELS ────────────────────────────────────────────────────────

FIB_RETRACEMENTS = [0.236, 0.382, 0.500, 0.618, 0.786]
FIB_EXTENSIONS   = [1.000, 1.272, 1.382, 1.618, 2.000, 2.618]

# Wave target projections by wave number
WAVE_TARGETS = {
    3: [1.618, 2.618],   # Wave 3 extends to 1.618x or 2.618x of Wave 1
    5: [0.618, 1.000],   # Wave 5 = 0.618x or 1.000x of waves 1+3 net
    "C": [1.000, 1.618], # Wave C = 1.000x or 1.618x of Wave A
}

# ─── MODEL CONFIG ─────────────────────────────────────────────────────────────

MODEL_CONFIG = {
    "cnn_lstm": {
        "sequence_len":   60,    # Candles fed into CNN+LSTM
        "cnn_filters":    [32, 64, 128],
        "lstm_units":     [128, 64],
        "dropout":        0.3,
        "learning_rate":  0.001,
    },
    "wave_transformer": {
        "sequence_len":   60,
        "d_model":        128,
        "nhead":          8,
        "num_layers":     4,
        "dropout":        0.1,
        "learning_rate":  0.0001,
    },
    "xgboost": {
        "n_estimators":   500,
        "max_depth":      6,
        "learning_rate":  0.05,
        "subsample":      0.8,
        "colsample_bytree": 0.8,
        "eval_metric":    "logloss",
    },
    "ensemble": {
        # Weights for weighted-average ensemble (tuned on backtests)
        "weights": {
            "cnn_lstm":         0.35,
            "wave_transformer": 0.35,
            "xgboost":          0.30,
        },
        "min_confidence": 0.60,   # Minimum confidence to emit a signal
        "agreement_bonus": 0.05,  # Bonus when all models agree direction
    },
}

# ─── SIGNAL CONFIG ────────────────────────────────────────────────────────────

SIGNAL_CONFIG = {
    "min_rr_ratio":        1.5,    # Minimum risk/reward to emit signal
    "max_sl_pct":          0.08,   # Max stop loss 8% from entry
    "tp_partial_exit": {
        "tp1_pct": 0.33,           # Close 33% at TP1
        "tp2_pct": 0.33,           # Close 33% at TP2
        "tp3_pct": 0.34,           # Close 34% at TP3
    },
    "trailing_stop_atr_mult": 2.0, # Trailing stop = 2.0 × ATR
}

# ─── RISK CONFIG ─────────────────────────────────────────────────────────────

RISK_CONFIG = {
    "max_risk_per_trade":  0.02,   # Risk 2% of account per trade
    "max_open_positions":  5,      # Max concurrent positions
    "max_correlation":     0.7,    # Skip if correlated pair already open
}

# ─── FEATURE COLUMNS (for ML models) ─────────────────────────────────────────

# FEATURE_COLUMNS_V2 — matches IndicatorEngine v2 output (87 features)
# Imported directly from utils.indicators for single source of truth.
# This alias is kept for backward compatibility.
from utils.indicators import FEATURE_COLUMNS_V2 as FEATURE_COLUMNS