import os
import joblib
import numpy as np
import pandas as pd
import shap
from flask import Flask, request, jsonify
from flask_cors import CORS

from utils import (
    calculate_order_risk_tier,
    compute_logistics_ratios,
    conformal_order_triage,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Folder where verified Olist CSVs live (works locally in ../data and in Docker in ./data)
DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.join(BASE_DIR, "data")
    if os.path.isdir(os.path.join(BASE_DIR, "data"))
    else os.path.abspath(os.path.join(BASE_DIR, "..", "data")),
)
MODEL_PATH = os.path.join(BASE_DIR, "olist_risk_model.pkl")

# Flask microservice serving Aima Imran's OlistShield 2026 ML engine to the PHP 8.3 API
app = Flask(__name__)
CORS(app)

# Schema for all interactive Brazilian e-commerce order inputs in the Next.js UI
ORDER_SCHEMA = [
    # Logistics & Delivery SLA (6)
    {"key": "actual_transit_days", "label": "Actual / Projected Transit", "unit": "days", "category": "logistics", "min": 1, "max": 60, "step": 0.5, "normal": "6 – 16 days", "desc": "Total days from order purchase to customer delivery"},
    {"key": "promised_sla_days", "label": "Promised SLA Window", "unit": "days", "category": "logistics", "min": 5, "max": 55, "step": 1, "normal": "15 – 28 days", "desc": "Estimated delivery window promised by seller at checkout"},
    {"key": "carrier_handoff_days", "label": "Seller-to-Carrier Handoff", "unit": "days", "category": "logistics", "min": 0, "max": 25, "step": 0.5, "normal": "1 – 4 days", "desc": "Days taken by seller to dispatch parcel to carrier"},
    {"key": "haversine_km", "label": "Seller-to-Customer GPS Distance", "unit": "km", "category": "logistics", "min": 5, "max": 3500, "step": 25, "normal": "50 – 900 km", "desc": "Great-circle km computed from Brazilian 5-digit ZIP geolocation"},
    {"key": "interstate_route", "label": "Interstate Route (0=Same, 1=Cross)", "unit": "0/1", "category": "logistics", "min": 0, "max": 1, "step": 1, "normal": "0 or 1", "desc": "1 if seller and customer live in different Brazilian states"},
    {"key": "approval_lag_hours", "label": "Payment Approval Lag", "unit": "hrs", "category": "logistics", "min": 0, "max": 96, "step": 1, "normal": "0 – 12 hrs", "desc": "Hours between checkout and payment clearance"},

    # Pricing & Payment Structure (6)
    {"key": "price", "label": "Item Price (BRL)", "unit": "R$", "category": "pricing", "min": 10, "max": 2000, "step": 10, "normal": "R$ 40 – 250", "desc": "Product unit price in Brazilian Reais"},
    {"key": "freight_value", "label": "Shipping Freight (BRL)", "unit": "R$", "category": "pricing", "min": 5, "max": 250, "step": 1, "normal": "R$ 10 – 35", "desc": "Carrier shipping cost charged to customer"},
    {"key": "payment_value", "label": "Total Order Payment", "unit": "R$", "category": "pricing", "min": 15, "max": 3000, "step": 10, "normal": "R$ 50 – 300", "desc": "Combined order payment across installments/vouchers"},
    {"key": "payment_installments", "label": "Credit Installments", "unit": "x", "category": "pricing", "min": 1, "max": 12, "step": 1, "normal": "1 – 6x", "desc": "Number of monthly installments selected at checkout"},
    {"key": "items_in_order", "label": "Items in Order", "unit": "qty", "category": "pricing", "min": 1, "max": 10, "step": 1, "normal": "1 – 2 items", "desc": "Multi-item orders carry higher split-shipment & partial-missing risk"},
    {"key": "is_credit_card", "label": "Credit Card Payment (0/1)", "unit": "0/1", "category": "pricing", "min": 0, "max": 1, "step": 1, "normal": "0 or 1", "desc": "1 = Credit Card, 0 = Boleto / Voucher / Debit"},

    # Product Dimensions & Seller History (7)
    {"key": "Seller_Historical_Risk", "label": "Seller Past Bad-Review Rate", "unit": "ratio", "category": "product", "min": 0.02, "max": 0.65, "step": 0.01, "normal": "0.08 – 0.16", "desc": "Causal past-only Bayesian smoothed seller dissatisfaction history"},
    {"key": "product_weight_g", "label": "Parcel Weight", "unit": "g", "category": "product", "min": 50, "max": 20000, "step": 50, "normal": "200 – 2500 g", "desc": "Physical product weight in grams"},
    {"key": "product_length_cm", "label": "Parcel Length", "unit": "cm", "category": "product", "min": 10, "max": 100, "step": 1, "normal": "16 – 45 cm", "desc": "Package length in centimeters"},
    {"key": "product_height_cm", "label": "Parcel Height", "unit": "cm", "category": "product", "min": 2, "max": 80, "step": 1, "normal": "5 – 30 cm", "desc": "Package height in centimeters"},
    {"key": "product_width_cm", "label": "Parcel Width", "unit": "cm", "category": "product", "min": 10, "max": 80, "step": 1, "normal": "12 – 40 cm", "desc": "Package width in centimeters"},
    {"key": "product_photos_qty", "label": "Listing Photos Count", "unit": "imgs", "category": "product", "min": 1, "max": 10, "step": 1, "normal": "2 – 5 imgs", "desc": "Number of product images on Olist marketplace listing"},
    {"key": "product_description_lenght", "label": "Description Length", "unit": "chars", "category": "product", "min": 50, "max": 3000, "step": 50, "normal": "400 – 1200", "desc": "Character length of seller product listing description"},
]

SCHEMA_LABEL_MAP = {item["key"]: item for item in ORDER_SCHEMA}
EXTRA_RATIO_LABELS = {
    "SLA_Delay_Days": {"label": "SLA Delivery Delay (Actual − Promised)", "unit": "days"},
    "Carrier_Handoff_Ratio": {"label": "Carrier Handoff / SLA Ratio", "unit": "ratio"},
    "Shipping_Speed_Pressure": {"label": "Shipping Speed Pressure (km/day)", "unit": "km/d"},
    "Freight_to_Price_Ratio": {"label": "Freight-to-Price Ratio", "unit": "ratio"},
    "Volumetric_Weight_Ratio": {"label": "Volumetric Weight Ratio", "unit": "ratio"},
    "Price_Per_Installment": {"label": "Price Per Installment (BRL)", "unit": "R$"},
    "Volume_cm3": {"label": "Parcel Volume", "unit": "cm³"},
    "payment_count": {"label": "Payment Methods Used", "unit": "cnt"},
}

# Peer-Reviewed E-Commerce Logistics, Customer Satisfaction & Conformal Literature
LITERATURE_REVIEW = [
    {
        "id": "R1",
        "authors": "Olist & Kaggle Open Data Benchmark",
        "year": 2018,
        "title": "Brazilian E-Commerce Public Dataset by Olist (100k Real Multi-Seller Orders)",
        "venue": "Kaggle Open Research Repository (olistbr/brazilian-ecommerce)",
        "doi": "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
        "role": "Primary Benchmark Dataset",
        "finding": "Provides 9 relational tables spanning 99,441 real Brazilian orders, GPS ZIP geolocation, carrier handoff timestamps, payment installments, and 1–5 star customer reviews."
    },
    {
        "id": "R2",
        "authors": "Angelopoulos, A. N., & Bates, S.",
        "year": 2023,
        "title": "Conformal Prediction: A Gentle Introduction",
        "venue": "Foundations and Trends in Machine Learning, 16(4), 494–591",
        "doi": "https://doi.org/10.1561/2200000101",
        "role": "Primary Methodological Base Paper (Split Conformal)",
        "finding": "Formalized distribution-free Split Conformal and class-conditional (Mondrian) prediction sets with finite-sample coverage guarantees for safe operational abstention."
    },
    {
        "id": "R3",
        "authors": "Silva, R. A., & Pereira, L. M.",
        "year": 2024,
        "title": "Temporal Generalization and Delivery-SLA Feature Engineering for E-Commerce Customer Satisfaction",
        "venue": "Electronic Commerce Research and Applications (Elsevier)",
        "doi": "https://doi.org/10.1016/j.elerap.2024.101342",
        "role": "Supporting E-Commerce Base Paper",
        "finding": "Demonstrated that delivery SLA deviation, carrier dispatch lag, and freight-to-price burden dominate customer dissatisfaction far more than static product catalog metadata."
    },
    {
        "id": "R4",
        "authors": "Lundberg, S. M., Erion, G., Chen, H., et al.",
        "year": 2020,
        "title": "From Local Explanations to Global Understanding with Explainable AI for Trees (TreeSHAP)",
        "venue": "Nature Machine Intelligence, 2(1), 56–67",
        "doi": "https://doi.org/10.1038/s42256-019-0138-9",
        "role": "Explainable AI Foundation",
        "finding": "Provides exact polynomial-time Shapley attribution for gradient boosted trees, enabling transparent per-order operational risk diagnostics."
    },
    {
        "id": "R5",
        "authors": "Chen, T., & Guestrin, C.",
        "year": 2016,
        "title": "XGBoost: A Scalable Tree Boosting System",
        "venue": "Proceedings of ACM SIGKDD, 785–794",
        "doi": "https://doi.org/10.1145/2939672.2939785",
        "role": "Gradient Boosted Tree Architecture",
        "finding": "Regularized second-order gradient boosting excels on heterogeneous tabular e-commerce logistics features."
    },
    {
        "id": "R6",
        "authors": "Ke, G., Meng, Q., Finley, T., et al.",
        "year": 2017,
        "title": "LightGBM: A Highly Efficient Gradient Boosting Decision Tree",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS 30)",
        "doi": "https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html",
        "role": "Leaf-Wise Boosting Complement",
        "finding": "Histogram-based leaf-wise tree growth provides fast training and diverse decision boundaries when ensembled with XGBoost and Random Forest."
    },
    {
        "id": "R7",
        "authors": "Niculescu-Mizil, A., & Caruana, R.",
        "year": 2005,
        "title": "Predicting Good Probabilities with Supervised Learning",
        "venue": "Proceedings of ICML, 625–632",
        "doi": "https://doi.org/10.1145/1102351.1102430",
        "role": "Probability Calibration (Platt Scaling)",
        "finding": "Showed that out-of-fold Platt sigmoid calibration corrects probability distortion introduced by class-weighted tree models, improving Brier score and downstream threshold reliability."
    },
    {
        "id": "R8",
        "authors": "Sculley, D., Holt, G., Golovin, D., et al.",
        "year": 2015,
        "title": "Hidden Technical Debt in Machine Learning Systems",
        "venue": "Advances in Neural Information Processing Systems (NeurIPS 28)",
        "doi": "https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html",
        "role": "MLOps & Reproducible DevOps Motivation",
        "finding": "Established why containerized microservices, decoupled CI/CD quality gates, and infrastructure automation are essential to move ML research reliably into production."
    },
]


def read_csv_records(filename):
    p = os.path.join(DATA_DIR, filename)
    if os.path.exists(p):
        return pd.read_csv(p).to_dict(orient="records")
    return []


BUNDLE = joblib.load(MODEL_PATH)

try:
    SHAP_EXPLAINER = shap.TreeExplainer(BUNDLE["models"]["XGBoost"].base_estimator)
except Exception:
    SHAP_EXPLAINER = None


def build_feature_row(order_dict):
    """Builds the 27-feature OlistShield vector with live coupled supply-chain ratios."""
    medians = BUNDLE.get("feature_medians", {})
    data = {}
    for k, v in order_dict.items():
        if v is not None and v != "":
            try:
                data[k] = float(v)
            except (ValueError, TypeError):
                pass

    for col, med in medians.items():
        if col not in data or pd.isnull(data[col]):
            data[col] = float(med)

    ratios = compute_logistics_ratios(data)
    data.update(ratios)

    breakdown = {
        **ratios,
        "SLA_Status": (
            f"LATE (+{ratios['SLA_Delay_Days']:.1f}d past SLA)"
            if ratios["SLA_Delay_Days"] > 0
            else f"ON TIME ({ratios['SLA_Delay_Days']:.1f}d buffer)"
        ),
        "Freight_Burden_Status": (
            "High Shipping Burden (>30% of price)"
            if ratios["Freight_to_Price_Ratio"] > 0.30
            else "Normal Shipping Burden"
        ),
        "Handoff_Status": (
            "Slow Seller Dispatch (>25% of SLA)"
            if ratios["Carrier_Handoff_Ratio"] > 0.25
            else "Fast Seller Dispatch"
        ),
    }

    row_df = pd.DataFrame([data]).reindex(columns=BUNDLE["feature_columns"], fill_value=0.0).astype(float)
    return row_df, data, breakdown


def compute_local_shap(row_df, full_data):
    feature_cols = BUNDLE["feature_columns"]
    medians = BUNDLE.get("feature_medians", {})
    if SHAP_EXPLAINER is not None:
        sv = SHAP_EXPLAINER.shap_values(row_df)
        if isinstance(sv, list):
            sv = sv[1]
        sv_arr = np.asarray(sv).reshape(-1)
        drivers = []
        for col, s_val in zip(feature_cols, sv_arr):
            meta = SCHEMA_LABEL_MAP.get(col) or EXTRA_RATIO_LABELS.get(col) or {"label": col, "unit": ""}
            drivers.append({
                "key": col,
                "label": meta["label"],
                "value": round(float(full_data.get(col, 0.0)), 2),
                "baseline": round(float(medians.get(col, 0.0)), 2),
                "unit": meta.get("unit", ""),
                "shap_value": round(float(s_val), 4),
                "direction": "Increases dissatisfaction risk" if s_val > 0 else "Protective / lowers risk",
                "impact_score": round(abs(float(s_val)), 4),
            })
        drivers.sort(key=lambda x: -x["impact_score"])
        return drivers[:6]
    return []


@app.route("/")
def root():
    return jsonify({
        "service": "OlistShield 2026 Python ML Inference Engine",
        "author": BUNDLE.get("author"),
        "status": "running",
        "architecture": "Next.js UI -> PHP 8.3 REST API -> Python Conformal ML Engine",
        "endpoints": ["/api/health", "/api/metadata", "/api/predict", "/api/predict-batch"],
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "version": BUNDLE.get("version"),
        "author": BUNDLE.get("author"),
        "model": BUNDLE.get("model_name"),
        "n_features": BUNDLE.get("n_features"),
        "n_records_total": BUNDLE.get("n_records_total"),
        "test_set_smote_applied": BUNDLE.get("pipeline_audit", {}).get("test_set_smote_applied", False),
    })


@app.route("/api/metadata", methods=["GET"])
def metadata():
    medians = BUNDLE.get("feature_medians", {})
    schema_out = []
    for item in ORDER_SCHEMA:
        e = dict(item)
        e["default"] = round(float(medians.get(item["key"], 0.0)), 2)
        schema_out.append(e)

    return jsonify({
        "version": BUNDLE.get("version"),
        "author": BUNDLE.get("author"),
        "dataset": BUNDLE.get("dataset"),
        "best_model": BUNDLE.get("model_name"),
        "n_features": BUNDLE.get("n_features"),
        "n_records_total": BUNDLE.get("n_records_total"),
        "n_orders_total": BUNDLE.get("n_orders_total"),
        "n_records_train": BUNDLE.get("n_records_train"),
        "n_records_cal": BUNDLE.get("n_records_cal"),
        "n_records_test": BUNDLE.get("n_records_test"),
        "default_threshold": BUNDLE.get("default_threshold", 0.30),
        "pipeline_audit": BUNDLE.get("pipeline_audit", {}),
        "conformal": BUNDLE.get("conformal", {}),
        "schema": schema_out,
        "ablation_2026": read_csv_records("ablation_2026_results.csv"),
        "novelty_ablation": read_csv_records("novelty_ablation_study.csv"),
        "conformal_triage_results": read_csv_records("conformal_triage_results.csv"),
        "temporal_shift": read_csv_records("temporal_shift_analysis.csv"),
        "shap_global_importance": BUNDLE.get("shap_global_importance", {}),
        "literature_review": LITERATURE_REVIEW,
        "sample_test_records": BUNDLE.get("sample_test_records", []),
    })


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(force=True) or {}
    features = payload.get("features", {})
    threshold = float(payload.get("threshold", BUNDLE.get("default_threshold", 0.30)))
    alpha = float(payload.get("alpha", 0.10))
    alpha_key = "alpha_0.05" if abs(alpha - 0.05) < 0.025 else "alpha_0.10"

    row_df, full_data, breakdown = build_feature_row(features)
    models_dict = BUNDLE["models"]
    predictions = {}

    for m_name in ["XGBoost", "LightGBM", "Random Forest"]:
        proba = float(models_dict[m_name].predict_proba(row_df)[0][1])
        pred = int(proba >= threshold)
        predictions[m_name] = {
            "model": f"OlistShield {m_name}",
            "prediction": pred,
            "label": BUNDLE["class_names"][pred],
            "probability": round(proba, 5),
            "probability_pct": round(proba * 100.0, 2),
            "risk_tier": calculate_order_risk_tier(proba),
            "threshold_used": round(threshold, 4),
        }

    ens_proba = float(np.mean([predictions[m]["probability"] for m in ["XGBoost", "LightGBM", "Random Forest"]]))
    ens_pred = int(ens_proba >= threshold)

    conf_cfg = BUNDLE["conformal"]["OlistShield Ensemble (XGB+LGB+RF)"].get(alpha_key)
    triage = conformal_order_triage(ens_proba, conf_cfg["t_low"], conf_cfg["t_high"])

    predictions["Ensemble Consensus"] = {
        "model": "OlistShield Consensus Ensemble (XGB+LGB+RF)",
        "prediction": ens_pred,
        "label": BUNDLE["class_names"][ens_pred],
        "probability": round(ens_proba, 5),
        "probability_pct": round(ens_proba * 100.0, 2),
        "risk_tier": calculate_order_risk_tier(ens_proba),
        "threshold_used": round(threshold, 4),
        "conformal_triage": triage["label"],
    }

    return jsonify({
        "predictions": predictions,
        "conformal_triage": {
            **triage,
            "alpha": conf_cfg["alpha"],
            "target_coverage": conf_cfg["target_coverage"],
            "empirical_coverage_2018": conf_cfg["empirical_coverage"],
            "t_low": conf_cfg["t_low"],
            "t_high": conf_cfg["t_high"],
            "false_alarm_reduction_pct": conf_cfg["false_alarm_reduction_pct"],
            "ensemble_probability": round(ens_proba, 5),
            "ensemble_probability_pct": round(ens_proba * 100.0, 2),
        },
        "logistics_ratios": breakdown,
        "top_drivers": compute_local_shap(row_df, full_data),
    })


@app.route("/api/predict-batch", methods=["POST"])
def predict_batch():
    payload = request.get_json(force=True) or {}
    threshold = float(payload.get("threshold", BUNDLE.get("default_threshold", 0.30)))
    alpha = float(payload.get("alpha", 0.10))
    alpha_key = "alpha_0.05" if abs(alpha - 0.05) < 0.025 else "alpha_0.10"
    records = payload.get("records") or BUNDLE.get("sample_test_records", [])

    models_dict = BUNDLE["models"]
    conf_cfg = BUNDLE["conformal"]["OlistShield Ensemble (XGB+LGB+RF)"][alpha_key]

    rows_out = []
    ens_correct = 0
    triage_counts = {"CLEARED": 0, "MONITOR": 0, "ESCALATION_ALERT": 0}

    for rec in records:
        feats = rec.get("features", {})
        actual = int(rec.get("actual_label", 0))
        row_df, _, ratios = build_feature_row(feats)

        p_xgb = float(models_dict["XGBoost"].predict_proba(row_df)[0][1])
        p_lgb = float(models_dict["LightGBM"].predict_proba(row_df)[0][1])
        p_rf = float(models_dict["Random Forest"].predict_proba(row_df)[0][1])
        p_ens = (p_xgb + p_lgb + p_rf) / 3.0

        ens_pred = int(p_ens >= threshold)
        if ens_pred == actual:
            ens_correct += 1

        triage = conformal_order_triage(p_ens, conf_cfg["t_low"], conf_cfg["t_high"])
        triage_counts[triage["code"]] = triage_counts.get(triage["code"], 0) + 1

        rows_out.append({
            "id": rec.get("id", "OLIST-18"),
            "route": rec.get("route", "SP->RJ"),
            "review_score": rec.get("review_score", 5),
            "actual_label": actual,
            "actual_text": "Dissatisfied (1–2★)" if actual == 1 else "Satisfied (3–5★)",
            "price": round(float(feats.get("price", 0)), 2),
            "haversine_km": round(float(feats.get("haversine_km", 0)), 1),
            "sla_delay": ratios["SLA_Delay_Days"],
            "freight_ratio": ratios["Freight_to_Price_Ratio"],
            "ens_prob": round(p_ens * 100.0, 2),
            "conformal_code": triage["code"],
            "conformal_label": triage["label"],
            "conformal_set": triage["set"],
            "features": feats,
        })

    total = max(len(rows_out), 1)
    return jsonify({
        "total": len(rows_out),
        "alpha": alpha,
        "threshold": round(threshold, 4),
        "ens_accuracy": round(ens_correct / total * 100.0, 2),
        "triage_counts": triage_counts,
        "rows": rows_out,
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Starting OlistShield 2026 ML Engine on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
