"""
WaveAI Pro — LightGBM Model
=============================
Upgrade 3 new model: LightGBM with DART boosting.

Why LightGBM improves over XGBoost:
  - Leaf-wise growth vs level-wise: finds better splits on financial data
  - DART boosting: dropout regularisation prevents overfitting on noisy TF data
  - Faster training (histogram-based): enables hyperparameter search
  - Better at high-cardinality categorical splits (wave phases)
  - SHAP integration for interpretable feature importance
  - Native handling of missing values (important after dropna gaps)
"""

import os
import numpy as np
from typing import Dict, List, Optional
from loguru import logger

try:
    import lightgbm as lgb
    from sklearn.preprocessing import LabelEncoder
    import joblib
    LGB_AVAILABLE = True
except ImportError:
    LGB_AVAILABLE = False
    logger.warning("LightGBM not installed. Run: pip install lightgbm")

from models.cnn_lstm import WAVE_CLASSES, N_WAVES


# ─── LIGHTGBM WAVE CLASSIFIER ────────────────────────────────────────────────

class LightGBMWaveClassifier:
    """Multi-class Elliott Wave classifier using LightGBM DART boosting."""

    def __init__(self, config: Optional[Dict] = None):
        if not LGB_AVAILABLE:
            raise RuntimeError("lightgbm not installed")
        cfg = config or {}
        self.params = {
            "objective":       "multiclass",
            "num_class":       N_WAVES,
            "boosting_type":   cfg.get("boosting",    "dart"),   # DART for regularisation
            "n_estimators":    cfg.get("n_estimators", 600),
            "max_depth":       cfg.get("max_depth",    -1),       # No limit (leaf-wise)
            "num_leaves":      cfg.get("num_leaves",   63),
            "learning_rate":   cfg.get("learning_rate", 0.05),
            "subsample":       cfg.get("subsample",    0.8),
            "colsample_bytree":cfg.get("colsample_bytree", 0.8),
            "min_child_samples": 20,
            "reg_alpha":       0.1,
            "reg_lambda":      0.1,
            "drop_rate":       0.1,          # DART dropout rate
            "skip_drop":       0.5,          # Probability to skip dropout
            "metric":          "multi_logloss",
            "verbose":         -1,
            "n_jobs":          -1,
            "random_state":    42,
        }
        self.model = lgb.LGBMClassifier(**self.params)
        self.le    = LabelEncoder()

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        import pandas as pd
        y_enc = self.le.fit_transform(y_train)

        # Convert to DataFrame so LightGBM stores feature names.
        # This prevents "X does not have valid feature names" warnings at predict.
        from models.xgboost_model import XGB_FEATURES
        feat_names = XGB_FEATURES[:X_train.shape[1]] if hasattr(X_train, 'shape') else None
        X_tr = pd.DataFrame(X_train, columns=feat_names) if feat_names else X_train
        X_v  = pd.DataFrame(X_val,   columns=feat_names) if (X_val is not None and feat_names) else X_val

        # Class-balanced sample weights (same fix as XGBoost)
        from collections import Counter
        counts  = Counter(y_enc)
        total   = len(y_enc)
        n_cls   = max(counts.keys()) + 1
        weights = np.array([total / (n_cls * counts.get(c, 1)) for c in y_enc])

        cbs = [lgb.early_stopping(50, verbose=False),
               lgb.log_evaluation(-1)] if X_val is not None else []
        eval_set = [(X_v, self.le.transform(y_val))] if X_val is not None else None
        self.model.fit(
            X_tr, y_enc,
            sample_weight=weights,
            eval_set=eval_set,
            callbacks=cbs if cbs else None,
        )
        self._feat_names = feat_names
        logger.info(f"LightGBM wave classifier trained on {len(X_train)} samples")

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import pandas as pd
        feat_names = getattr(self, "_feat_names", None)
        X_in = pd.DataFrame(X, columns=feat_names[:X.shape[1]]) if feat_names else X
        probs = self.model.predict_proba(X_in)
        if probs.shape[1] < N_WAVES:
            pad   = np.zeros((probs.shape[0], N_WAVES - probs.shape[1]))
            probs = np.hstack([probs, pad])
        return probs

    def feature_importance(self, feature_names: Optional[List[str]] = None) -> Dict:
        imp = self.model.feature_importances_
        names = feature_names or [f"f{i}" for i in range(len(imp))]
        return dict(sorted(zip(names, imp), key=lambda x: -x[1]))

    def shap_values(self, X: np.ndarray):
        """Return SHAP values for explainability (requires shap package)."""
        try:
            import shap
            explainer = shap.TreeExplainer(self.model)
            return explainer.shap_values(X)
        except ImportError:
            logger.warning("shap not installed: pip install shap")
            return None

    def save(self, path: str):
        joblib.dump({"model": self.model, "le": self.le, "params": self.params}, path)
        logger.info(f"LightGBM wave classifier saved to {path}")

    def load(self, path: str):
        data = joblib.load(path)
        self.model  = data["model"]
        self.le     = data["le"]
        self.params = data.get("params", self.params)


# ─── LIGHTGBM DIRECTION CLASSIFIER ───────────────────────────────────────────

class LightGBMDirectionClassifier:
    """Binary direction classifier (LONG=1 / SHORT=0) with DART boosting."""

    def __init__(self, config: Optional[Dict] = None):
        if not LGB_AVAILABLE:
            raise RuntimeError("lightgbm not installed")
        cfg = config or {}
        self.params = {
            "objective":       "binary",
            "boosting_type":   cfg.get("boosting",    "dart"),
            "n_estimators":    cfg.get("n_estimators", 500),
            "max_depth":       cfg.get("max_depth",    -1),
            "num_leaves":      cfg.get("num_leaves",   63),
            "learning_rate":   cfg.get("learning_rate", 0.05),
            "subsample":       cfg.get("subsample",    0.8),
            "colsample_bytree":cfg.get("colsample_bytree", 0.8),
            "min_child_samples": 20,
            "reg_alpha":       0.1,
            "reg_lambda":      0.1,
            "drop_rate":       0.1,
            "skip_drop":       0.5,
            "scale_pos_weight": 1.0,
            "metric":          "binary_logloss",
            "verbose":         -1,
            "n_jobs":          -1,
            "random_state":    42,
        }
        self.model = lgb.LGBMClassifier(**self.params)

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        import pandas as pd
        from models.xgboost_model import XGB_FEATURES
        feat_names = XGB_FEATURES[:X_train.shape[1]] if hasattr(X_train, 'shape') else None
        X_tr = pd.DataFrame(X_train, columns=feat_names) if feat_names else X_train
        X_v  = pd.DataFrame(X_val,   columns=feat_names) if (X_val is not None and feat_names) else X_val

        cbs = [lgb.early_stopping(50, verbose=False),
               lgb.log_evaluation(-1)] if X_val is not None else []
        eval_set = [(X_v, y_val)] if X_val is not None else None
        self.model.fit(
            X_tr, y_train,
            eval_set=eval_set,
            callbacks=cbs if cbs else None,
        )
        self._feat_names = feat_names
        logger.info(f"LightGBM direction classifier trained on {len(X_train)} samples")

    def predict_proba_long(self, X: np.ndarray) -> np.ndarray:
        import pandas as pd
        feat_names = getattr(self, "_feat_names", None)
        X_in = pd.DataFrame(X, columns=feat_names[:X.shape[1]]) if feat_names else X
        return self.model.predict_proba(X_in)[:, 1]

    def predict(self, X: np.ndarray) -> List[str]:
        return ["LONG" if v == 1 else "SHORT" for v in self.model.predict(X)]

    def save(self, path: str):
        joblib.dump(self.model, path)

    def load(self, path: str):
        self.model = joblib.load(path)


# ─── COMBINED PREDICTOR ───────────────────────────────────────────────────────

class LightGBMPredictor:
    """
    Gracefully degrades to a neutral stub when LightGBM is not installed.
    Install with: pip install lightgbm
    """
    def __init__(self, wave_path: Optional[str] = None, dir_path: Optional[str] = None):
        self.available = LGB_AVAILABLE
        if not LGB_AVAILABLE:
            logger.warning("LightGBM not installed — predictor will return neutral outputs.")
            self.wave_clf = None
            self.dir_clf  = None
            return
        self.wave_clf = LightGBMWaveClassifier()
        self.dir_clf  = LightGBMDirectionClassifier()
        if wave_path and os.path.exists(wave_path):
            self.wave_clf.load(wave_path)
        if dir_path and os.path.exists(dir_path):
            self.dir_clf.load(dir_path)

    def predict(self, X: np.ndarray) -> Dict:
        if not self.available or self.wave_clf is None:
            # Return neutral prediction — ensemble will still work with 4 models
            probs = np.ones(N_WAVES) / N_WAVES
            return {
                "wave":           "UNKNOWN",
                "wave_idx":       N_WAVES - 1,
                "wave_probs":     probs.tolist(),
                "direction":      "NEUTRAL",
                "direction_prob": 0.5,
                "confidence":     0.1,
            }
        wp   = self.wave_clf.predict_proba(X)[0]
        wi   = int(np.argmax(wp))
        dp   = float(self.dir_clf.predict_proba_long(X)[0])
        return {
            "wave":           WAVE_CLASSES[wi],
            "wave_idx":       wi,
            "wave_probs":     wp.tolist(),
            "direction":      "LONG" if dp > 0.5 else "SHORT",
            "direction_prob": dp,
            "confidence":     float(wp[wi]),
        }