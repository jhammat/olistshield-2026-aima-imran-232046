"""
OlistShield 2026 — Supply-Chain Feature Engineering, Conformal Triage & Calibrated Wrapper
Author: Aima Imran (Roll No. 232046, BSSE 7B, Air University Islamabad)
Dataset: Olist Brazilian E-Commerce Public Dataset (Kaggle, ~110,000+ Order-Item Records)
"""

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold


class CalibratedOlistModel:
    """
    Trains a class-weighted tree classifier strictly inside the 2016-2017 training split,
    then fits 3-fold Order-ID-grouped out-of-fold Platt probability calibration inside
    training only. Q1 2018 Calibration and Q2-Q3 2018 Future Test are NEVER touched.
    """

    def __init__(self, base_estimator, name="Model"):
        self.base_estimator = base_estimator
        self.name = name
        self.calibrator = LogisticRegression(C=1.0, solver="lbfgs")
        self.is_fitted = False

    @staticmethod
    def _raw_logit(estimator, X):
        p = np.clip(estimator.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, X, y, groups):
        gkf = GroupKFold(n_splits=3)
        oof_logits = np.zeros((len(y), 1), dtype=np.float64)
        for tr_idx, va_idx in gkf.split(X, y, groups):
            est = clone(self.base_estimator)
            est.fit(X.iloc[tr_idx], y[tr_idx])
            oof_logits[va_idx] = self._raw_logit(est, X.iloc[va_idx])

        self.calibrator.fit(oof_logits, y)
        self.base_estimator.fit(X, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X):
        logits = self._raw_logit(self.base_estimator, X)
        p1 = self.calibrator.predict_proba(logits)[:, 1]
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold=0.35):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(np.int8)

    @property
    def feature_importances_(self):
        return self.base_estimator.feature_importances_


def calculate_order_risk_tier(prob: float) -> str:
    """Categorizes calibrated dissatisfaction probability into operations risk tiers."""
    if not (0.0 <= prob <= 1.0):
        raise ValueError("Probability must be between 0.0 and 1.0")
    if prob >= 0.35:
        return "HIGH"
    elif prob >= 0.14:
        return "MODERATE"
    return "LOW"


def conformal_order_triage(prob: float, t_low: float, t_high: float) -> dict:
    """
    Maps a calibrated dissatisfaction probability into one of 3 actionable
    Mondrian Split Conformal e-commerce operations zones:
      - {0}    -> Cleared ({0})
      - {0, 1} -> Proactive Monitor ({0, 1}) — Send Tracking Update
      - {1}    -> Escalation Alert ({1}) — Trigger Retention Voucher
    """
    if not (0.0 <= prob <= 1.0):
        raise ValueError("Probability must be between 0.0 and 1.0")

    in_0 = prob <= t_high
    in_1 = prob >= t_low

    if in_0 and not in_1:
        return {
            "set": "{0}",
            "code": "CLEARED",
            "label": "Cleared ({0})",
            "action": "Standard fulfillment workflow; no manual customer support action required.",
            "color": "emerald",
        }
    elif in_1 and not in_0:
        return {
            "set": "{1}",
            "code": "ESCALATION_ALERT",
            "label": "Escalation Alert ({1})",
            "action": "High-confidence dissatisfaction risk: trigger proactive apology voucher & priority carrier follow-up before negative review.",
            "color": "rose",
        }
    elif in_0 and in_1:
        return {
            "set": "{0, 1}",
            "code": "MONITOR",
            "label": "Proactive Monitor ({0, 1}) — Tracking Check-In",
            "action": "Model abstains under conformal uncertainty guarantee; send automated WhatsApp/email tracking transparency update.",
            "color": "amber",
        }
    else:
        mid = 0.5 * (t_low + t_high)
        if prob >= mid:
            return {
                "set": "{1}",
                "code": "ESCALATION_ALERT",
                "label": "Escalation Alert ({1})",
                "action": "Trigger proactive apology voucher & priority support immediately.",
                "color": "rose",
            }
        return {
            "set": "{0}",
            "code": "CLEARED",
            "label": "Cleared ({0})",
            "action": "Standard fulfillment workflow; no manual support action required.",
            "color": "emerald",
        }


def compute_logistics_ratios(order_dict: dict) -> dict:
    """
    Computes the 7 coupled Brazilian e-commerce supply-chain & SLA ratios:
      1. Freight_to_Price_Ratio (freight_value / max(price, 1))
      2. Volume_cm3 (length * height * width)
      3. Volumetric_Weight_Ratio (weight_g / max(volume_cm3 / 5.0, 1.0))
      4. Shipping_Speed_Pressure (haversine_km / max(promised_sla_days, 1.0))
      5. Carrier_Handoff_Ratio (carrier_handoff_days / max(promised_sla_days, 1.0))
      6. SLA_Delay_Days (actual_transit_days - promised_sla_days)
      7. Price_Per_Installment (payment_value / max(payment_installments, 1.0))
    """
    price = max(float(order_dict.get("price", 89.9)), 1.0)
    freight = max(float(order_dict.get("freight_value", 18.5)), 0.0)
    pay_val = max(float(order_dict.get("payment_value", price + freight)), 1.0)
    installments = max(float(order_dict.get("payment_installments", 2.0)), 1.0)

    weight_g = max(float(order_dict.get("product_weight_g", 700.0)), 10.0)
    length_cm = max(float(order_dict.get("product_length_cm", 25.0)), 1.0)
    height_cm = max(float(order_dict.get("product_height_cm", 12.0)), 1.0)
    width_cm = max(float(order_dict.get("product_width_cm", 20.0)), 1.0)

    haversine_km = max(float(order_dict.get("haversine_km", 420.0)), 0.0)
    promised_sla = max(float(order_dict.get("promised_sla_days", 22.0)), 1.0)
    handoff_days = max(float(order_dict.get("carrier_handoff_days", 2.5)), 0.0)
    actual_transit = max(float(order_dict.get("actual_transit_days", 11.0)), 0.5)

    volume_cm3 = length_cm * height_cm * width_cm
    freight_to_price = freight / price
    vol_weight_ratio = weight_g / max(volume_cm3 / 5.0, 1.0)
    speed_pressure = haversine_km / promised_sla
    handoff_ratio = handoff_days / promised_sla
    sla_delay = actual_transit - promised_sla
    price_per_inst = pay_val / installments

    return {
        "Freight_to_Price_Ratio": round(freight_to_price, 4),
        "Volume_cm3": round(volume_cm3, 1),
        "Volumetric_Weight_Ratio": round(vol_weight_ratio, 4),
        "Shipping_Speed_Pressure": round(speed_pressure, 2),
        "Carrier_Handoff_Ratio": round(handoff_ratio, 4),
        "SLA_Delay_Days": round(sla_delay, 2),
        "Price_Per_Installment": round(price_per_inst, 2),
    }
