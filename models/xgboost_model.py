"""
WaveAI Pro — XGBoost Feature Model
=====================================
Gradient-boosted tree model operating on hand-crafted Elliott Wave
features. Faster to train than deep models and highly interpretable.
Complements the CNN+LSTM and Transformer in the ensemble.

Features used:
  - All technical indicators from IndicatorEngine
  - Wave-specific features: current wave phase, Fibonacci zone, pivot flags
  - Multi-timeframe RSI/trend alignment
"""

import os
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from loguru import logger

try:
    import xgboost as xgb
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    import joblib
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    logger.warning("XGBoost not installed. Run: pip install xgboost scikit-learn joblib")

from models.cnn_lstm import WAVE_CLASSES, N_WAVES


# ─── FEATURE BUILDER ──────────────────────────────────────────────────────────

# XGB_FEATURES — updated to match IndicatorEngine v2 column names exactly.
# Uses all non-injected columns from FEATURE_COLUMNS_V2 as flat features.
XGB_FEATURES = [
    # Price
    "returns", "log_returns", "hl_pct", "co_pct", "roc_10", "roc_5",
    # Heikin-Ashi
    "ha_body", "ha_trend", "ha_upper_wick", "ha_lower_wick",
    # Moving average distances (v2 names: ema_21_n, not close_vs_ema21)
    "ema_8_n", "ema_21_n", "ema_55_n", "ema_200_n",
    "ema_21_vs_55", "ema_55_vs_200",
    # Momentum
    "rsi_7", "rsi_14", "rsi_21", "rsi_slope", "arsi_14",
    "macd_norm", "macd_hist_norm", "macd_cross",
    "stoch_k", "stoch_d", "stoch_cross",
    "cci_20", "mfi_14",
    # ADX / DMI
    "dmi_plus", "dmi_minus", "adx", "adx_trending",
    # Volatility
    "atr_14_n", "atr_ratio", "bb_width", "bb_pct", "hist_vol_20", "choppiness",
    "squeeze", "squeeze_momentum",
    # Volume
    "volume_ratio", "obv_norm", "close_vs_vwap", "delta_vol", "vol_breakout",
    # Ichimoku
    "ich_tenkan_n", "ich_kijun_n", "ich_above_cloud", "ich_tk_cross",
    # Market regime
    "regime_trend", "regime_vol",
    # Fractal
    "fractal_dim",
    # Price structure
    "pivot_high", "pivot_low", "hh_flag", "ll_flag", "inside_bar", "engulfing",
    # Elliott Wave (injected)
    "wave_phase", "wave_confidence", "fib_zone", "wave_degree",
    "mtf_trend_align", "mtf_wave_agree",
]

DIRECTION_FEATURES = XGB_FEATURES


def build_xgb_features(
    df_with_indicators: pd.DataFrame,
    wave_phase_series:  Optional[pd.Series] = None,
    wave_conf_series:   Optional[pd.Series] = None,
    fib_zone_series:    Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Build flat feature DataFrame for XGBoost/LightGBM.
    Uses v2 column names matching IndicatorEngine output.
    """
    feat = df_with_indicators.copy()
    feat["wave_phase"]      = wave_phase_series.values if wave_phase_series is not None else 0.0
    feat["wave_confidence"] = wave_conf_series.values  if wave_conf_series  is not None else 0.0
    feat["fib_zone"]        = fib_zone_series.values   if fib_zone_series   is not None else 0.0
    # Fill any injected columns not yet present
    for col in ["wave_degree", "mtf_trend_align", "mtf_wave_agree"]:
        if col not in feat.columns:
            feat[col] = 0.0
    available = [c for c in XGB_FEATURES if c in feat.columns]
    return feat[available].fillna(0.0)


# ─── XGBOOST MODELS ───────────────────────────────────────────────────────────

class XGBoostWaveClassifier:
    """
    Multi-class Elliott Wave classifier using native XGBoost API (xgb.train).

    Why native API instead of XGBClassifier sklearn wrapper:
    The sklearn wrapper validates that unique(y_train) == [0,1,...,num_class-1].
    This fails on short or trending timeframes where only 2-3 wave classes appear
    in the train split. The native API sets num_class explicitly and accepts any
    subset of labels as long as they are in [0, num_class-1].
    """

    def __init__(self, config: Optional[Dict] = None):
        if not XGB_AVAILABLE:
            raise RuntimeError("XGBoost not installed")
        cfg = config or {}
        self.params = {
            "objective":        "multi:softprob",
            "num_class":        N_WAVES,          # Fixed at 9 — never inferred
            "max_depth":        cfg.get("max_depth",        6),
            "learning_rate":    cfg.get("learning_rate",    0.05),
            "subsample":        cfg.get("subsample",        0.8),
            "colsample_bytree": cfg.get("colsample_bytree", 0.8),
            "eval_metric":      "mlogloss",
            "tree_method":      "hist",
            "nthread":          -1,
            "seed":             42,
            "verbosity":        0,
        }
        self.n_estimators = cfg.get("n_estimators", 500)
        self.booster = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ):
        from collections import Counter
        # Clip labels to valid range [0, N_WAVES-1]
        y_tr = np.clip(y_train, 0, N_WAVES - 1).astype(np.float32)
        y_v  = np.clip(y_val,   0, N_WAVES - 1).astype(np.float32) if y_val is not None else None

        # Class-balanced sample weights
        counts  = Counter(y_tr.astype(int).tolist())
        total   = len(y_tr)
        weights = np.array([
            total / (N_WAVES * max(counts.get(int(c), 1), 1))
            for c in y_tr
        ], dtype=np.float32)

        dtrain = xgb.DMatrix(X_train, label=y_tr, weight=weights)
        evals  = [(dtrain, "train")]
        if X_val is not None and y_v is not None:
            dval  = xgb.DMatrix(X_val, label=y_v)
            evals.append((dval, "val"))

        callbacks = [xgb.callback.EarlyStopping(rounds=50, save_best=True)]
        self.booster = xgb.train(
            self.params,
            dtrain,
            num_boost_round = self.n_estimators,
            evals           = evals,
            callbacks       = callbacks,
            verbose_eval    = False,
        )
        n_present = len(counts)
        logger.info(f"XGBoost wave classifier trained on {len(X_train)} samples "
                    f"({n_present}/{N_WAVES} wave classes present, num_class fixed=9)")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Returns probability array of shape (n_samples, N_WAVES)."""
        dmat  = xgb.DMatrix(X)
        probs = self.booster.predict(dmat)          # (n, N_WAVES) softprob
        # Reshape if needed (xgb returns flat for single sample)
        if probs.ndim == 1:
            probs = probs.reshape(-1, N_WAVES)
        if probs.shape[1] < N_WAVES:
            pad   = np.zeros((probs.shape[0], N_WAVES - probs.shape[1]))
            probs = np.hstack([probs, pad])
        return probs

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba(X)
        idxs  = probs.argmax(axis=1)
        return [WAVE_CLASSES[i] for i in idxs]

    def feature_importance(self) -> Dict[str, float]:
        if self.booster is None:
            return {}
        scores = self.booster.get_score(importance_type="gain")
        return dict(sorted(scores.items(), key=lambda x: -x[1]))

    def save(self, path: str):
        joblib.dump({"booster": self.booster, "params": self.params,
                     "n_estimators": self.n_estimators}, path)
        logger.info(f"XGBoost wave classifier saved to {path}")

    def load(self, path: str):
        data          = joblib.load(path)
        self.booster  = data["booster"]
        self.params   = data.get("params", self.params)
        self.n_estimators = data.get("n_estimators", self.n_estimators)
        logger.info(f"XGBoost wave classifier loaded from {path}")


class XGBoostDirectionClassifier:
    """
    Binary LONG/SHORT classifier using native XGBoost API.
    Uses binary:logistic objective — immune to single-class train split crashes.
    """

    def __init__(self, config: Optional[Dict] = None):
        if not XGB_AVAILABLE:
            raise RuntimeError("XGBoost not installed")
        cfg = config or {}
        self.params = {
            "objective":        "binary:logistic",
            "max_depth":        cfg.get("max_depth",        5),
            "learning_rate":    cfg.get("learning_rate",    0.05),
            "subsample":        cfg.get("subsample",        0.8),
            "colsample_bytree": cfg.get("colsample_bytree", 0.75),
            "eval_metric":      "logloss",
            "tree_method":      "hist",
            "nthread":          -1,
            "seed":             42,
            "verbosity":        0,
        }
        self.n_estimators = cfg.get("n_estimators", 400)
        self.booster = None

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,   # 0/1
        X_val:   Optional[np.ndarray] = None,
        y_val:   Optional[np.ndarray] = None,
    ):
        y_tr = np.clip(y_train, 0, 1).astype(np.float32)
        y_v  = np.clip(y_val,   0, 1).astype(np.float32) if y_val is not None else None

        # Auto-balance: weight minority class up
        n_pos = y_tr.sum(); n_neg = len(y_tr) - n_pos
        pos_w = n_neg / max(n_pos, 1)
        weights = np.where(y_tr == 1, pos_w, 1.0).astype(np.float32)

        dtrain = xgb.DMatrix(X_train, label=y_tr, weight=weights)
        evals  = [(dtrain, "train")]
        if X_val is not None and y_v is not None:
            dval  = xgb.DMatrix(X_val, label=y_v)
            evals.append((dval, "val"))

        callbacks = [xgb.callback.EarlyStopping(rounds=50, save_best=True)]
        self.booster = xgb.train(
            self.params,
            dtrain,
            num_boost_round = self.n_estimators,
            evals           = evals,
            callbacks       = callbacks,
            verbose_eval    = False,
        )
        n_long  = int(y_tr.sum())
        n_short = len(y_tr) - n_long
        logger.info(f"XGBoost direction classifier trained on {len(X_train)} samples "
                    f"(LONG={n_long}, SHORT={n_short})")

    def predict_proba_long(self, X: np.ndarray) -> np.ndarray:
        """Returns P(LONG) for each sample — shape (n,)."""
        dmat = xgb.DMatrix(X)
        return self.booster.predict(dmat)   # binary:logistic → direct probabilities

    def predict(self, X: np.ndarray) -> List[str]:
        probs = self.predict_proba_long(X)
        return ["LONG" if p > 0.5 else "SHORT" for p in probs]

    def save(self, path: str):
        joblib.dump({"booster": self.booster, "params": self.params,
                     "n_estimators": self.n_estimators}, path)

    def load(self, path: str):
        data = joblib.load(path)
        self.booster      = data["booster"]
        self.params       = data.get("params", self.params)
        self.n_estimators = data.get("n_estimators", self.n_estimators)


# ─── COMBINED PREDICTOR ───────────────────────────────────────────────────────

class XGBoostPredictor:
    """
    Wraps both classifiers for single-sample inference.
    Used by the Ensemble.
    """

    def __init__(
        self,
        wave_model_path: Optional[str] = None,
        dir_model_path:  Optional[str] = None,
    ):
        self.wave_clf = XGBoostWaveClassifier()
        self.dir_clf  = XGBoostDirectionClassifier()
        if wave_model_path and os.path.exists(wave_model_path):
            self.wave_clf.load(wave_model_path)
        if dir_model_path and os.path.exists(dir_model_path):
            self.dir_clf.load(dir_model_path)

    def predict(self, X: np.ndarray) -> Dict:
        """
        Args:
            X: (1, n_features) — single sample
        """
        wave_probs = self.wave_clf.predict_proba(X)[0]
        wave_idx   = int(np.argmax(wave_probs))
        dir_prob   = float(self.dir_clf.predict_proba_long(X)[0])

        return {
            "wave":           WAVE_CLASSES[wave_idx],
            "wave_idx":       wave_idx,
            "wave_probs":     wave_probs.tolist(),
            "direction":      "LONG" if dir_prob > 0.5 else "SHORT",
            "direction_prob": dir_prob,
            "confidence":     float(wave_probs[wave_idx]),   # max prob as confidence
        }