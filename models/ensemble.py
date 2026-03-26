"""
WaveAI Pro — Advanced Ensemble v2
5-model stacked ensemble with meta-learner + Platt calibration.
"""

import os
import numpy as np
from typing import Dict, List, Optional
from loguru import logger
import torch as _torch_check

def _safe_device(device: str) -> str:
    if device == "cuda" and not _torch_check.cuda.is_available():
        return "cpu"
    if device == "mps" and not (hasattr(_torch_check.backends, "mps") and _torch_check.backends.mps.is_available()):
        return "cpu"
    return device

try:
    from sklearn.linear_model import LogisticRegression
    import joblib
    SKLEARN_OK = True
except ImportError:
    SKLEARN_OK = False

from models.cnn_lstm         import CNNLSTMPredictor, WAVE_CLASSES, N_WAVES
from models.wave_transformer import WaveTransformerPredictor
from models.tcn_model        import TCNPredictor
from models.xgboost_model    import XGBoostPredictor
from models.lightgbm_model   import LightGBMPredictor


def _logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p))


class PlattScaler:
    def __init__(self):
        self.a = 1.0
        self.b = 0.0
        self._fitted = False

    def fit(self, probs, labels):
        try:
            from scipy.optimize import minimize
            def nll(params):
                a, b = params
                p = 1 / (1 + np.exp(-(a * _logit(probs) + b)))
                p = np.clip(p, 1e-7, 1 - 1e-7)
                return -np.mean(labels * np.log(p) + (1-labels) * np.log(1-p))
            res = minimize(nll, [1.0, 0.0], method="Nelder-Mead")
            self.a, self.b = res.x
            self._fitted = True
            logger.info(f"Platt scaler: a={self.a:.3f}, b={self.b:.3f}")
        except Exception as e:
            logger.warning(f"Platt fit failed: {e}")

    def calibrate(self, prob):
        if not self._fitted:
            return prob
        logit = _logit(np.array([prob]))[0]
        return float(np.clip(1 / (1 + np.exp(-(self.a * logit + self.b))), 0, 1))

    def save(self, path):
        if SKLEARN_OK:
            joblib.dump({"a": self.a, "b": self.b, "fitted": self._fitted}, path)

    def load(self, path):
        if SKLEARN_OK and os.path.exists(path):
            d = joblib.load(path)
            self.a, self.b, self._fitted = d["a"], d["b"], d.get("fitted", True)


class MetaLearner:
    def __init__(self):
        self.model = LogisticRegression(C=1.0, max_iter=500, random_state=42) if SKLEARN_OK else None
        self._fitted = False

    def _build_X(self, preds_list):
        rows = []
        for sample_preds in preds_list:
            row = []
            for pred in sample_preds:
                row.append(pred["direction_prob"])
                row.append(float(pred["wave_idx"]) / N_WAVES)
                row.append(float(pred["confidence"]))
            rows.append(row)
        return np.array(rows, dtype=np.float32)

    def fit(self, preds_list, labels):
        if not SKLEARN_OK or self.model is None:
            return
        X = self._build_X(preds_list)
        self.model.fit(X, labels.astype(int))
        self._fitted = True
        logger.info(f"MetaLearner fitted on {len(labels)} samples")

    def predict_proba(self, sample_preds):
        if not self._fitted or not SKLEARN_OK or self.model is None:
            return float(np.mean([p["direction_prob"] for p in sample_preds]))
        # _build_X expects a list-of-samples, each sample is a list-of-pred-dicts.
        # sample_preds is already [pred_dict, pred_dict, ...] for one sample,
        # so wrap it in one list: [sample_preds] = [[pred_dict, pred_dict, ...]]
        X = self._build_X([sample_preds])
        return float(self.model.predict_proba(X)[0, 1])

    def save(self, path):
        if SKLEARN_OK and self._fitted:
            joblib.dump(self.model, path)

    def load(self, path):
        if SKLEARN_OK and os.path.exists(path):
            self.model = joblib.load(path)
            self._fitted = True


def _regime_weights(regime, lgb_available=True):
    """
    Return per-model weights. If LightGBM is unavailable, redistribute
    its weight proportionally to the remaining 4 models.
    """
    if regime is None:
        w = {"cnn_lstm":0.20,"transformer":0.25,"tcn":0.25,"xgboost":0.15,"lightgbm":0.15}
    else:
        adx  = regime.get("adx", 0.0)
        chop = regime.get("choppiness", 50.0)
        atrr = regime.get("atr_ratio",  1.0)
        if adx > 0.25:
            w = {"cnn_lstm":0.18,"transformer":0.30,"tcn":0.28,"xgboost":0.12,"lightgbm":0.12}
        elif chop > 55:
            w = {"cnn_lstm":0.15,"transformer":0.15,"tcn":0.20,"xgboost":0.25,"lightgbm":0.25}
        elif atrr > 1.5:
            w = {"cnn_lstm":0.30,"transformer":0.20,"tcn":0.25,"xgboost":0.12,"lightgbm":0.13}
        else:
            w = {"cnn_lstm":0.20,"transformer":0.25,"tcn":0.25,"xgboost":0.15,"lightgbm":0.15}

    if not lgb_available:
        # Remove LightGBM weight and redistribute proportionally
        lgb_w = w.pop("lightgbm", 0.0)
        if lgb_w > 0 and w:
            total = sum(w.values())
            scale = (total + lgb_w) / total
            w = {k: round(v * scale, 6) for k, v in w.items()}
    return w


class AdvancedEnsemble:
    """5-model stacked ensemble with meta-learner + Platt calibration."""

    MIN_CONFIDENCE  = 0.62
    AGREEMENT_BONUS = 0.04

    def __init__(
        self,
        cnn_lstm_path=None, transformer_path=None, tcn_path=None,
        xgb_wave_path=None, xgb_dir_path=None,
        lgb_wave_path=None, lgb_dir_path=None,
        meta_path=None, platt_path=None,
        device="cpu",
    ):
        self.cnn_lstm    = CNNLSTMPredictor(cnn_lstm_path,    device)
        self.transformer = WaveTransformerPredictor(transformer_path, device)
        self.tcn         = TCNPredictor(tcn_path, device)
        self.xgboost     = XGBoostPredictor(xgb_wave_path, xgb_dir_path)
        self.lightgbm    = LightGBMPredictor(lgb_wave_path, lgb_dir_path)
        self.meta        = MetaLearner()
        self.platt       = PlattScaler()
        if meta_path and os.path.exists(meta_path):
            self.meta.load(meta_path)
        if platt_path and os.path.exists(platt_path):
            self.platt.load(platt_path)
        logger.info("AdvancedEnsemble initialised (5 models + meta + Platt)")

    def _get_preds(self, seq_features, flat_features):
        results = {}
        candidates = [
            ("cnn_lstm",    self.cnn_lstm,    seq_features),
            ("transformer", self.transformer, seq_features),
            ("tcn",         self.tcn,         seq_features),
            ("xgboost",     self.xgboost,     flat_features),
            ("lightgbm",    self.lightgbm,    flat_features),
        ]
        for name, model, feats in candidates:
            try:
                results[name] = model.predict(feats)
            except Exception as e:
                logger.warning(f"{name} predict error: {e}")
                results[name] = self._neutral()
        return results

    def predict(self, seq_features, flat_features, elliott_confidence=0.5, regime_features=None):
        all_preds   = self._get_preds(seq_features, flat_features)
        model_list  = list(all_preds.values())

        raw_dir_prob = self.meta.predict_proba(model_list) if self.meta._fitted else \
            sum(_regime_weights(regime_features, lgb_available=getattr(self.lightgbm, 'available', True))[n]*p["direction_prob"]
                for n,p in all_preds.items() if n in _regime_weights(regime_features, lgb_available=getattr(self.lightgbm, 'available', True)))
        cal_dir_prob = self.platt.calibrate(raw_dir_prob)
        direction    = "LONG" if cal_dir_prob > 0.5 else "SHORT"

        weights    = _regime_weights(regime_features, lgb_available=getattr(self.lightgbm, 'available', True))
        wave_probs = np.zeros(N_WAVES)
        for name, pred in all_preds.items():
            wave_probs += weights[name] * np.array(pred["wave_probs"])
        wave_idx   = int(np.argmax(wave_probs))
        wave_class = WAVE_CLASSES[wave_idx]

        dir_votes      = [p["direction"] for p in all_preds.values()]
        n_agree        = dir_votes.count(direction)
        dir_agreement  = n_agree / len(dir_votes)
        wave_votes     = [p["wave"] for p in all_preds.values()]
        wave_agreement = wave_votes.count(wave_class) / len(wave_votes)

        base_conf = cal_dir_prob if cal_dir_prob > 0.5 else 1 - cal_dir_prob
        raw_conf  = base_conf * (0.40*dir_agreement + 0.35*wave_agreement + 0.25*elliott_confidence)
        if n_agree >= 4:
            raw_conf = min(raw_conf + self.AGREEMENT_BONUS, 0.99)

        confidence_pct = round(raw_conf * 100, 1)
        signal_valid   = raw_conf >= self.MIN_CONFIDENCE

        return {
            "wave":           wave_class, "wave_idx": wave_idx,
            "wave_probs":     wave_probs.tolist(),
            "direction":      direction if signal_valid else "NEUTRAL",
            "direction_prob": round(cal_dir_prob, 4),
            "raw_dir_prob":   round(raw_dir_prob, 4),
            "confidence":     confidence_pct,
            "signal_valid":   signal_valid,
            "dir_agreement":  round(dir_agreement, 2),
            "wave_agreement": round(wave_agreement, 2),
            "model_scores":   {n: round(p["confidence"]*100,1) for n,p in all_preds.items()},
            "individual_predictions": {n:{"wave":p["wave"],"direction":p["direction"]}
                                        for n,p in all_preds.items()},
        }

    def fit_meta(self, seq_val, flat_val, y_dir_val, meta_save_path=None, platt_save_path=None):
        n = len(y_dir_val)
        logger.info(f"Fitting meta-learner + Platt on {n} validation samples…")
        all_sample_preds = []
        lgb_ok = getattr(self.lightgbm, "available", True)
        weights = _regime_weights(None, lgb_available=lgb_ok)
        for i in range(n):
            preds = self._get_preds(seq_val[i], flat_val[i:i+1])
            # Only include models that have weights (skip neutral LightGBM stub)
            active_preds = {k: v for k, v in preds.items() if k in weights}
            all_sample_preds.append(list(active_preds.values()))
        self.meta.fit(all_sample_preds, y_dir_val)
        meta_probs = np.array([self.meta.predict_proba(sp) for sp in all_sample_preds])
        self.platt.fit(meta_probs, y_dir_val)
        if meta_save_path:
            self.meta.save(meta_save_path)
        if platt_save_path:
            self.platt.save(platt_save_path)
        cal_probs = np.array([self.platt.calibrate(p) for p in meta_probs])
        acc = ((cal_probs > 0.5).astype(int) == y_dir_val.astype(int)).mean()
        logger.info(f"Meta+Platt val accuracy: {acc:.1%}")
        return acc

    @staticmethod
    def _neutral():
        probs = np.ones(N_WAVES) / N_WAVES
        return {"wave":"UNKNOWN","wave_idx":N_WAVES-1,"wave_probs":probs.tolist(),
                "direction":"NEUTRAL","direction_prob":0.5,"confidence":0.1}


# Backward-compatible alias so server.py / signal_generator.py still work
EnsemblePredictor = AdvancedEnsemble