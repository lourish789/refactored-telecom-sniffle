"""Model serving layer: loads trained artifacts and scores subscribers.

Combined risk score = 0.5 * isolation-forest anomaly + 0.5 * xgboost fraud
probability, both in [0, 1]. Risk bands come from config thresholds.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

import config


class FraudScorer:
    def __init__(self):
        self.scaler = joblib.load(config.SCALER_PATH)
        self.iso = joblib.load(config.ISO_FOREST_PATH)
        self.xgb = joblib.load(config.XGB_PATH)
        # Reference range so streamed batches get the same anomaly normalization
        ref = pd.read_parquet(config.FEATURES_PATH)
        raw = self.iso.decision_function(self.scaler.transform(ref[config.FEATURE_COLUMNS].values))
        self._raw_min, self._raw_max = float(raw.min()), float(raw.max())
        self._raw_range = max(self._raw_max - self._raw_min, 1e-9)

    def score(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Score feature rows; returns the frame with score & risk columns added."""
        X = self.scaler.transform(feats[config.FEATURE_COLUMNS].values)
        raw = self.iso.decision_function(X)
        iso_score = np.clip(
            (self._raw_max - raw) / self._raw_range, 0, 1
        )
        xgb_score = self.xgb.predict_proba(X)[:, 1]
        out = feats.copy()
        out["iso_score"] = np.round(iso_score, 4)
        out["xgb_score"] = np.round(xgb_score, 4)
        out["risk_score"] = np.round(0.5 * iso_score + 0.5 * xgb_score, 4)
        # >= thresholds, matching the dashboard ("high >= 0.75"). pd.cut's
        # right-inclusive bins put exactly 0.75 in "medium".
        out["risk_band"] = np.select(
            [out["risk_score"] >= config.RISK_HIGH, out["risk_score"] >= config.RISK_MEDIUM],
            ["high", "medium"],
            default="low",
        )
        return out
