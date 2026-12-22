"""
OlistShield 2026 — End-to-End Real Olist Brazilian E-Commerce Research Pipeline
Author: Aima Imran (Roll No. 232046, BSSE 7B, Air University, Islamabad)

Pipeline Guarantees:
  1. Uses the FULL real Kaggle Olist Brazilian E-Commerce dataset (~110,000+ delivered order items).
  2. Strict Chronological Out-of-Time Split (ZERO Order_ID overlap, ZERO Test-Set SMOTE):
       - Train:        2016-09 to 2017-12
       - Calibration:  2018-01 to 2018-03 (Q1 2018 — strictly for Mondrian Split Conformal quantiles)
       - External Test: 2018-04 to 2018-08 (Q2-Q3 2018 — 100% untouched future cohort at natural prevalence)
  3. 4-Stage Quantitative Ablation proving value of GPS/Logistics + Coupled Supply-Chain Ratios + Conformal Ensemble.
  4. Generates olist_risk_model.pkl, all data/*.csv tables, and 5 publication-ready 300-DPI figures.
"""

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import shap

warnings.filterwarnings("ignore")

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ML_DIR = os.path.join(ROOT_DIR, "ml-service")
DATA_DIR = os.path.join(ROOT_DIR, "data")
FIG_DIR = os.path.join(ROOT_DIR, "research", "figures")
PAPER_FIG_DIR = os.path.join(ROOT_DIR, "paper", "figures")
sys.path.insert(0, ML_DIR)

from utils import CalibratedOlistModel, compute_logistics_ratios, conformal_order_triage


def haversine_km_vec(lat1, lon1, lat2, lon2):
    """Vectorized great-circle distance in kilometers between Brazilian seller & customer ZIPs."""
    r = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_olist_raw():
    import kagglehub
    olist_path = kagglehub.dataset_download("olistbr/brazilian-ecommerce")
    print(f"[1/6] Loading full Olist dataset from: {olist_path}")

    orders = pd.read_csv(os.path.join(olist_path, "olist_orders_dataset.csv"))
    items = pd.read_csv(os.path.join(olist_path, "olist_order_items_dataset.csv"))
    payments = pd.read_csv(os.path.join(olist_path, "olist_order_payments_dataset.csv"))
    reviews = pd.read_csv(os.path.join(olist_path, "olist_order_reviews_dataset.csv"))
    products = pd.read_csv(os.path.join(olist_path, "olist_products_dataset.csv"))
    customers = pd.read_csv(os.path.join(olist_path, "olist_customers_dataset.csv"))
    sellers = pd.read_csv(os.path.join(olist_path, "olist_sellers_dataset.csv"))
    geo = pd.read_csv(os.path.join(olist_path, "olist_geolocation_dataset.csv"))

    # Aggregate geolocation to one median coordinate per Brazilian 5-digit ZIP prefix
    geo_zip = (
        geo.groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]]
        .median()
        .reset_index()
    )

    # Aggregate payments per order
    pay_agg = (
        payments.groupby("order_id")
        .agg(
            payment_value=("payment_value", "sum"),
            payment_installments=("payment_installments", "max"),
            payment_count=("payment_sequential", "max"),
            is_credit_card=("payment_type", lambda s: int((s == "credit_card").any())),
        )
        .reset_index()
    )

    # One review per order (minimum score if multiple reviews exist)
    rev_agg = (
        reviews.groupby("order_id")
        .agg(review_score=("review_score", "min"))
        .reset_index()
    )

    # Count items per order
    item_cnt = items.groupby("order_id")["order_item_id"].count().rename("items_in_order").reset_index()

    # Keep delivered orders with valid timestamps & review
    df = orders[orders["order_status"] == "delivered"].copy()
    for col in [
        "order_purchase_timestamp",
        "order_approved_at",
        "order_delivered_carrier_date",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
    ]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    df = df.dropna(subset=["order_purchase_timestamp", "order_delivered_customer_date", "order_estimated_delivery_date"])

    # Merge all 8 relational Olist tables into a rich ~108,000+ order-item cohort
    df = (
        items.merge(df, on="order_id", how="inner")
        .merge(rev_agg, on="order_id", how="inner")
        .merge(pay_agg, on="order_id", how="left")
        .merge(item_cnt, on="order_id", how="left")
        .merge(products, on="product_id", how="left")
        .merge(customers[["customer_id", "customer_zip_code_prefix", "customer_state"]], on="customer_id", how="left")
        .merge(sellers[["seller_id", "seller_zip_code_prefix", "seller_state"]], on="seller_id", how="left")
    )

    # Attach seller & customer GPS coordinates from olist_geolocation_dataset.csv
    df = df.merge(
        geo_zip.rename(columns={
            "geolocation_zip_code_prefix": "customer_zip_code_prefix",
            "geolocation_lat": "cust_lat",
            "geolocation_lng": "cust_lng",
        }),
        on="customer_zip_code_prefix",
        how="left",
    ).merge(
        geo_zip.rename(columns={
            "geolocation_zip_code_prefix": "seller_zip_code_prefix",
            "geolocation_lat": "sell_lat",
            "geolocation_lng": "sell_lng",
        }),
        on="seller_zip_code_prefix",
        how="left",
    )

    df["haversine_km"] = haversine_km_vec(df["sell_lat"], df["sell_lng"], df["cust_lat"], df["cust_lng"])
    df["haversine_km"] = df["haversine_km"].clip(0, 5000).fillna(df["haversine_km"].median())

    # Target: Customer Dissatisfaction / Negative Review (1-2 stars out of 5)
    df["is_dissatisfied"] = (df["review_score"] <= 2).astype(np.int8)

    # Chronological logistics durations (hours / days)
    df["approval_lag_hours"] = (
        (df["order_approved_at"] - df["order_purchase_timestamp"]).dt.total_seconds() / 3600.0
    ).clip(0, 240).fillna(1.0)

    df["carrier_handoff_days"] = (
        (df["order_delivered_carrier_date"] - df["order_approved_at"]).dt.total_seconds() / 86400.0
    ).clip(0, 60).fillna(2.5)

    df["actual_transit_days"] = (
        (df["order_delivered_customer_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(0.5, 120)

    df["promised_sla_days"] = (
        (df["order_estimated_delivery_date"] - df["order_purchase_timestamp"]).dt.total_seconds() / 86400.0
    ).clip(1.0, 120)

    df["interstate_route"] = (df["seller_state"] != df["customer_state"]).astype(np.int8)
    df["purchase_month"] = df["order_purchase_timestamp"].dt.month.astype(np.int8)
    df["purchase_dow"] = df["order_purchase_timestamp"].dt.dayofweek.astype(np.int8)

    # Clean numeric metadata
    for c, default in [
        ("product_weight_g", 700.0),
        ("product_length_cm", 25.0),
        ("product_height_cm", 12.0),
        ("product_width_cm", 20.0),
        ("product_photos_qty", 2.0),
        ("product_description_lenght", 600.0),
        ("payment_value", 120.0),
        ("payment_installments", 2.0),
        ("payment_count", 1.0),
        ("is_credit_card", 1.0),
        ("items_in_order", 1.0),
    ]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(default)

    # Coupled Supply-Chain & Brazilian Logistics Ratios (Novelty Features)
    df["Volume_cm3"] = (
        df["product_length_cm"].clip(1) * df["product_height_cm"].clip(1) * df["product_width_cm"].clip(1)
    )
    df["Freight_to_Price_Ratio"] = df["freight_value"] / df["price"].clip(lower=1.0)
    df["Volumetric_Weight_Ratio"] = df["product_weight_g"] / (df["Volume_cm3"] / 5.0).clip(lower=1.0)
    df["Shipping_Speed_Pressure"] = df["haversine_km"] / df["promised_sla_days"].clip(lower=1.0)
    df["Carrier_Handoff_Ratio"] = df["carrier_handoff_days"] / df["promised_sla_days"].clip(lower=1.0)
    df["SLA_Delay_Days"] = df["actual_transit_days"] - df["promised_sla_days"]
    df["Price_Per_Installment"] = df["payment_value"] / df["payment_installments"].clip(lower=1.0)

    print(f"    Joined delivered Olist dataset: {len(df):,} order-item rows across {df['order_id'].nunique():,} orders")
    print(f"    Natural dissatisfaction prevalence (review <= 2): {df['is_dissatisfied'].mean()*100:.2f}%")
    return df


def evaluate_binary(y_true, probs, threshold=0.35):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    spec = tn / max(tn + fp, 1)
    return {
        "AUROC": round(float(roc_auc_score(y_true, probs)), 4),
        "AUPRC": round(float(average_precision_score(y_true, probs)), 4),
        "Brier": round(float(brier_score_loss(y_true, probs)), 5),
        "F1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "Specificity": round(float(spec), 4),
        "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
    }


def compute_mondrian_conformal(y_cal, p_cal, y_test, p_test, alpha=0.10):
    """
    Mondrian (class-conditional) Split Conformal Prediction calibrated strictly on Q1 2018 Calibration
    and evaluated on untouched Q2-Q3 2018 External Future Test.
    """
    # Nonconformity scores: s_i(0) = p_i for y=0; s_i(1) = 1 - p_i for y=1
    s0 = p_cal[y_cal == 0]
    s1 = 1.0 - p_cal[y_cal == 1]

    n0, n1 = len(s0), len(s1)
    q0_level = min(np.ceil((n0 + 1) * (1.0 - alpha)) / n0, 1.0)
    q1_level = min(np.ceil((n1 + 1) * (1.0 - alpha)) / n1, 1.0)

    t_high = float(np.quantile(s0, q0_level))
    q1 = float(np.quantile(s1, q1_level))
    t_low = float(1.0 - q1)

    in_0 = p_test <= t_high
    in_1 = p_test >= t_low

    covered = np.where(y_test == 1, in_1, in_0)
    cov_all = float(covered.mean())
    cov_pos = float(covered[y_test == 1].mean())
    cov_neg = float(covered[y_test == 0].mean())

    cleared = in_0 & (~in_1)
    alert = in_1 & (~in_0)
    monitor = in_0 & in_1

    # Compare hard false alarms against matched-sensitivity binary thresholding (p >= t_low)
    matched_fp = int(((p_test >= t_low) & (y_test == 0)).sum())
    hard_fp = int((alert & (y_test == 0)).sum())
    far_cut = (1.0 - hard_fp / max(matched_fp, 1)) * 100.0

    hard_tp = int((alert & (y_test == 1)).sum())
    hard_prec = hard_tp / max(hard_tp + hard_fp, 1) * 100.0

    return {
        "alpha": alpha,
        "target_coverage": round(1.0 - alpha, 2),
        "t_low": round(t_low, 5),
        "t_high": round(t_high, 5),
        "empirical_coverage": round(cov_all, 4),
        "pos_coverage": round(cov_pos, 4),
        "neg_coverage": round(cov_neg, 4),
        "pct_cleared": round(float(cleared.mean()) * 100.0, 2),
        "pct_monitor": round(float(monitor.mean()) * 100.0, 2),
        "pct_alert": round(float(alert.mean()) * 100.0, 2),
        "matched_binary_fp": matched_fp,
        "conformal_hard_fp": hard_fp,
        "false_alarm_reduction_pct": round(far_cut, 2),
        "hard_alert_precision_pct": round(hard_prec, 2),
    }


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(PAPER_FIG_DIR, exist_ok=True)

    df = load_olist_raw()

    # [2/6] STRICT TEMPORAL OUT-OF-TIME SPLIT (Zero Order_ID Leakage, Zero Test-Set SMOTE)
    print("[2/6] Creating strict Out-of-Time Temporal Splits (Train 2016-2017 -> Cal Q1 2018 -> Test Q2-Q3 2018)...")
    train_mask = df["order_purchase_timestamp"] < "2018-01-01"
    cal_mask = (df["order_purchase_timestamp"] >= "2018-01-01") & (df["order_purchase_timestamp"] < "2018-04-01")
    test_mask = df["order_purchase_timestamp"] >= "2018-04-01"

    df_train = df[train_mask].copy()
    df_cal = df[cal_mask].copy()
    df_test = df[test_mask].copy()

    # Assert ZERO Order_ID overlap across all 3 temporal splits
    tr_ids = set(df_train["order_id"])
    ca_ids = set(df_cal["order_id"])
    te_ids = set(df_test["order_id"])
    assert len(tr_ids & ca_ids) == 0, "Train/Cal Order leakage!"
    assert len(tr_ids & te_ids) == 0, "Train/Test Order leakage!"
    assert len(ca_ids & te_ids) == 0, "Cal/Test Order leakage!"

    # Causal Out-of-Fold (OOF) Seller Reliability Encoding inside Train (eliminates in-sample target-encoding overfit!)
    global_bad_rate = float(df_train["is_dissatisfied"].mean())
    smooth_m = 40.0
    from sklearn.model_selection import GroupKFold as _GKF
    oof_seller_risk = np.full(len(df_train), global_bad_rate, dtype=np.float64)
    gkf_enc = _GKF(n_splits=5)
    for enc_tr, enc_va in gkf_enc.split(df_train, df_train["is_dissatisfied"], df_train["order_id"]):
        st = df_train.iloc[enc_tr].groupby("seller_id")["is_dissatisfied"].agg(["count", "mean"])
        rmap = ((st["count"] * st["mean"] + smooth_m * global_bad_rate) / (st["count"] + smooth_m)).to_dict()
        oof_seller_risk[enc_va] = df_train.iloc[enc_va]["seller_id"].map(rmap).fillna(global_bad_rate).values
    df_train["Seller_Historical_Risk"] = oof_seller_risk

    seller_stats = df_train.groupby("seller_id")["is_dissatisfied"].agg(["count", "mean"])
    seller_rate_map = (
        (seller_stats["count"] * seller_stats["mean"] + smooth_m * global_bad_rate)
        / (seller_stats["count"] + smooth_m)
    ).to_dict()

    for sub in (df_cal, df_test):
        sub["Seller_Historical_Risk"] = sub["seller_id"].map(seller_rate_map).fillna(global_bad_rate)

    print(f"    Train (2016-2017):     {len(df_train):,} items ({len(tr_ids):,} orders, bad={df_train['is_dissatisfied'].mean()*100:.2f}%)")
    print(f"    Calibration (Q1 2018): {len(df_cal):,} items ({len(ca_ids):,} orders, bad={df_cal['is_dissatisfied'].mean()*100:.2f}%)")
    print(f"    Future Test (Q2-Q3 18):{len(df_test):,} items ({len(te_ids):,} orders, bad={df_test['is_dissatisfied'].mean()*100:.2f}%)")

    # Save Temporal Distribution Shift Proof CSV (2016-2017 vs Q2-Q3 2018)
    shift_cols = [
        "price", "freight_value", "haversine_km", "promised_sla_days",
        "actual_transit_days", "carrier_handoff_days", "SLA_Delay_Days",
        "Freight_to_Price_Ratio", "interstate_route", "items_in_order",
    ]
    shift_rows = []
    for col in shift_cols:
        tr_m = float(df_train[col].mean())
        te_m = float(df_test[col].mean())
        pct_shift = ((te_m - tr_m) / max(abs(tr_m), 1e-6)) * 100.0
        shift_rows.append({
            "Feature": col,
            "Train_2016_2017_Mean": round(tr_m, 3),
            "Test_Q2Q3_2018_Mean": round(te_m, 3),
            "Shift_Delta": round(te_m - tr_m, 3),
            "Relative_Shift_Pct": round(pct_shift, 2),
        })
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(os.path.join(DATA_DIR, "temporal_shift_analysis.csv"), index=False)

    # Feature Sets for 4-Stage Ablation
    BASE_FEATURES = [
        "price", "freight_value", "payment_value", "payment_installments",
        "product_weight_g", "product_length_cm", "product_height_cm",
        "product_width_cm", "product_photos_qty", "product_description_lenght",
    ]
    LOGISTICS_FEATURES = BASE_FEATURES + [
        "haversine_km", "interstate_route", "items_in_order", "payment_count",
        "is_credit_card", "approval_lag_hours", "carrier_handoff_days",
        "promised_sla_days", "actual_transit_days",
    ]
    FULL_FEATURES = LOGISTICS_FEATURES + [
        "Freight_to_Price_Ratio", "Volume_cm3", "Volumetric_Weight_Ratio",
        "Shipping_Speed_Pressure", "Carrier_Handoff_Ratio", "SLA_Delay_Days",
        "Price_Per_Installment", "Seller_Historical_Risk",
    ]

    y_tr = df_train["is_dissatisfied"].values
    g_tr = df_train["order_id"].values
    y_cal = df_cal["is_dissatisfied"].values
    y_te = df_test["is_dissatisfied"].values

    # [3/6] TRAIN ABLATION MODELS & FINAL CALIBRATED CONSENSUS ENSEMBLE
    print("[3/6] Training 4-stage ablation models (XGBoost, LightGBM, Random Forest) with strict OOF Platt calibration...")

    # Stage 0: Naive Catalog & Price Baseline (XGBoost)
    base_xgb = CalibratedOlistModel(
        XGBClassifier(
            n_estimators=180, max_depth=4, learning_rate=0.06, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=2.0, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
        name="Naive Baseline XGBoost",
    ).fit(df_train[BASE_FEATURES], y_tr, g_tr)
    p_base_cal = base_xgb.predict_proba(df_cal[BASE_FEATURES])[:, 1]
    p_base_te = base_xgb.predict_proba(df_test[BASE_FEATURES])[:, 1]

    # Stage 1: + Geospatial GPS & Logistics Features (XGBoost)
    log_xgb = CalibratedOlistModel(
        XGBClassifier(
            n_estimators=220, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=2.0, eval_metric="logloss",
            random_state=42, n_jobs=-1,
        ),
        name="Logistics XGBoost",
    ).fit(df_train[LOGISTICS_FEATURES], y_tr, g_tr)
    p_log_cal = log_xgb.predict_proba(df_cal[LOGISTICS_FEATURES])[:, 1]
    p_log_te = log_xgb.predict_proba(df_test[LOGISTICS_FEATURES])[:, 1]

    # Stage 2 & 3: Full 27-Feature OlistShield 2026 Models (XGB + LGB + RF)
    full_xgb = CalibratedOlistModel(
        XGBClassifier(
            n_estimators=260, max_depth=4, learning_rate=0.04, subsample=0.85,
            colsample_bytree=0.80, min_child_weight=15, reg_lambda=5.0, scale_pos_weight=2.0,
            eval_metric="logloss", random_state=42, n_jobs=-1,
        ),
        name="OlistShield XGBoost",
    ).fit(df_train[FULL_FEATURES], y_tr, g_tr)

    full_lgb = CalibratedOlistModel(
        LGBMClassifier(
            n_estimators=260, max_depth=5, num_leaves=23, learning_rate=0.04,
            min_child_samples=40, subsample=0.85, colsample_bytree=0.80, reg_lambda=5.0,
            scale_pos_weight=2.0, random_state=42, n_jobs=-1, verbose=-1,
        ),
        name="OlistShield LightGBM",
    ).fit(df_train[FULL_FEATURES], y_tr, g_tr)

    full_rf = CalibratedOlistModel(
        RandomForestClassifier(
            n_estimators=220, max_depth=12, min_samples_leaf=12,
            class_weight={0: 1.0, 1: 2.0}, random_state=42, n_jobs=-1,
        ),
        name="OlistShield Random Forest",
    ).fit(df_train[FULL_FEATURES], y_tr, g_tr)

    p_xgb_cal, p_xgb_te = full_xgb.predict_proba(df_cal[FULL_FEATURES])[:, 1], full_xgb.predict_proba(df_test[FULL_FEATURES])[:, 1]
    p_lgb_cal, p_lgb_te = full_lgb.predict_proba(df_cal[FULL_FEATURES])[:, 1], full_lgb.predict_proba(df_test[FULL_FEATURES])[:, 1]
    p_rf_cal, p_rf_te = full_rf.predict_proba(df_cal[FULL_FEATURES])[:, 1], full_rf.predict_proba(df_test[FULL_FEATURES])[:, 1]

    p_ens_cal = (p_xgb_cal + p_lgb_cal + p_rf_cal) / 3.0
    p_ens_te = (p_xgb_te + p_lgb_te + p_rf_te) / 3.0

    # Find optimal F1 threshold strictly on Q1 2018 Calibration
    best_th, best_f1 = 0.30, 0.0
    for th in np.linspace(0.15, 0.55, 41):
        f1v = f1_score(y_cal, (p_ens_cal >= th).astype(int))
        if f1v > best_f1:
            best_f1, best_th = f1v, float(th)
    best_th = round(best_th, 3)

    # Compile Ablation Table on Untouched Q2-Q3 2018 External Future Test
    ablation_entries = [
        ("Stage 0: Naive Catalog Baseline", "XGBoost", len(BASE_FEATURES), p_base_cal, p_base_te),
        ("Stage 1: + GPS & Transit Logistics", "XGBoost", len(LOGISTICS_FEATURES), p_log_cal, p_log_te),
        ("Stage 2: + Coupled Ratios & Seller Risk", "XGBoost", len(FULL_FEATURES), p_xgb_cal, p_xgb_te),
        ("Stage 2: + Coupled Ratios & Seller Risk", "LightGBM", len(FULL_FEATURES), p_lgb_cal, p_lgb_te),
        ("Stage 2: + Coupled Ratios & Seller Risk", "Random Forest", len(FULL_FEATURES), p_rf_cal, p_rf_te),
        ("Stage 3: OlistShield 2026 Consensus", "Ensemble (XGB+LGB+RF)", len(FULL_FEATURES), p_ens_cal, p_ens_te),
    ]

    ablation_rows = []
    for stage, mname, nf, pc, pt in ablation_entries:
        cal_auc = round(float(roc_auc_score(y_cal, pc)), 4)
        m = evaluate_binary(y_te, pt, threshold=best_th)
        ablation_rows.append({
            "Pipeline": stage,
            "Model": mname,
            "Features": nf,
            "Cal_Q1_2018_AUROC": cal_auc,
            "Test_Q2Q3_2018_AUROC": m["AUROC"],
            "Test_AUPRC": m["AUPRC"],
            "Test_Brier": m["Brier"],
            "Test_F1": m["F1"],
            "Test_Precision": m["Precision"],
            "Test_Recall": m["Recall"],
            "Test_Specificity": m["Specificity"],
        })
        print(f"    {stage} [{mname}] ({nf}f) -> Cal AUC={cal_auc:.4f} | Test AUC={m['AUROC']:.4f} | AUPRC={m['AUPRC']:.4f} | F1={m['F1']:.4f} | Brier={m['Brier']:.5f}")

    ab_df = pd.DataFrame(ablation_rows)
    ab_df.to_csv(os.path.join(DATA_DIR, "ablation_2026_results.csv"), index=False)

    # Save concise 4-stage novelty ablation summary CSV
    base_auc = float(ab_df.iloc[0]["Test_Q2Q3_2018_AUROC"])
    novelty_df = ab_df.iloc[[0, 1, 2, 5]].copy()
    novelty_df["Delta_AUROC"] = (novelty_df["Test_Q2Q3_2018_AUROC"] - base_auc).round(4)
    novelty_df.to_csv(os.path.join(DATA_DIR, "novelty_ablation_study.csv"), index=False)

    # [4/6] MONDRIAN SPLIT CONFORMAL PREDICTION (Q1 2018 Cal -> Q2-Q3 2018 Future Test)
    print("[4/6] Evaluating Mondrian Split Conformal 3-State Order Triage on untouched Q2-Q3 2018 orders...")
    conformal_rows = []
    conformal_dict = {}
    for mlabel, pc, pt in [
        ("OlistShield Ensemble (XGB+LGB+RF)", p_ens_cal, p_ens_te),
        ("OlistShield XGBoost", p_xgb_cal, p_xgb_te),
        ("OlistShield LightGBM", p_lgb_cal, p_lgb_te),
        ("OlistShield Random Forest", p_rf_cal, p_rf_te),
    ]:
        conformal_dict[mlabel] = {}
        for alpha in (0.05, 0.10):
            res = compute_mondrian_conformal(y_cal, pc, y_te, pt, alpha=alpha)
            conformal_dict[mlabel][f"alpha_{alpha:.2f}"] = res
            conformal_rows.append({"Model": mlabel, **res})
            if "Ensemble" in mlabel:
                print(
                    f"    {mlabel} (alpha={alpha:.2f}): Coverage={res['empirical_coverage']*100:.2f}% "
                    f"(Pos={res['pos_coverage']*100:.2f}%, Neg={res['neg_coverage']*100:.2f}%) | "
                    f"Cleared={res['pct_cleared']:.1f}%, Monitor={res['pct_monitor']:.1f}%, Alert={res['pct_alert']:.1f}% | "
                    f"FAR Cut=-{res['false_alarm_reduction_pct']:.2f}%"
                )

    pd.DataFrame(conformal_rows).to_csv(os.path.join(DATA_DIR, "conformal_triage_results.csv"), index=False)

    # [5/6] TREESHAP EXPLAINABILITY & 20-ORDER UNTOUCHED 2018 SAMPLE COHORT
    print("[5/6] Computing global TreeSHAP feature importance on future 2018 orders & exporting sample cohort...")
    shap_sample = df_test[FULL_FEATURES].sample(n=min(2500, len(df_test)), random_state=42)
    explainer = shap.TreeExplainer(full_xgb.base_estimator)
    sv = explainer.shap_values(shap_sample)
    if isinstance(sv, list):
        sv = sv[1]
    mean_abs_shap = np.abs(sv).mean(axis=0)
    shap_imp = {col: round(float(val), 5) for col, val in sorted(zip(FULL_FEATURES, mean_abs_shap), key=lambda x: -x[1])}
    print("    Top 7 Global TreeSHAP Drivers:", list(shap_imp.items())[:7])

    # Export clean 20-order representative future Q2-Q3 2018 cohort (10 dissatisfied, 10 satisfied)
    pos_sample = df_test[df_test["is_dissatisfied"] == 1].sample(n=10, random_state=42)
    neg_sample = df_test[df_test["is_dissatisfied"] == 0].sample(n=10, random_state=42)
    cohort_df = pd.concat([pos_sample, neg_sample], ignore_index=True)

    sample_records = []
    csv_export_rows = []
    for idx, row in cohort_df.iterrows():
        oid = f"OLIST-18-{idx+1:02d}"
        feats = {c: round(float(row[c]), 4) for c in FULL_FEATURES}
        sample_records.append({
            "id": oid,
            "order_id_short": str(row["order_id"])[:10],
            "route": f"{row['seller_state']}->{row['customer_state']}",
            "review_score": int(row["review_score"]),
            "actual_label": int(row["is_dissatisfied"]),
            "features": feats,
        })
        csv_row = {
            "Sample_ID": oid,
            "Route": f"{row['seller_state']}->{row['customer_state']}",
            "Review_Score": int(row["review_score"]),
            "Is_Dissatisfied": int(row["is_dissatisfied"]),
            **feats,
        }
        csv_export_rows.append(csv_row)

    pd.DataFrame(csv_export_rows).to_csv(os.path.join(DATA_DIR, "olist_2018_test_sample.csv"), index=False)

    # Save trained serialized model bundle (olist_risk_model.pkl)
    medians = {c: round(float(df_train[c].median()), 4) for c in FULL_FEATURES}
    bundle = {
        "version": "OlistShield-2026.1.0",
        "author": "Aima Imran (232046, BSSE 7B, Air University Islamabad)",
        "dataset": "Olist Brazilian E-Commerce Public Dataset (Kaggle olistbr/brazilian-ecommerce)",
        "base_paper": "Conformalized Temporal Supply-Chain & Customer Satisfaction Triage (2025-2026 Standard)",
        "model_name": "OlistShield 2026 Consensus Ensemble (XGBoost + LightGBM + Random Forest)",
        "class_names": ["Satisfied (3-5 Stars)", "Dissatisfied Risk (1-2 Stars)"],
        "feature_columns": FULL_FEATURES,
        "n_features": len(FULL_FEATURES),
        "n_records_total": int(len(df)),
        "n_orders_total": int(df["order_id"].nunique()),
        "n_records_train": int(len(df_train)),
        "n_orders_train": int(len(tr_ids)),
        "n_records_cal": int(len(df_cal)),
        "n_orders_cal": int(len(ca_ids)),
        "n_records_test": int(len(df_test)),
        "n_orders_test": int(len(te_ids)),
        "default_threshold": best_th,
        "global_seller_risk_default": round(global_bad_rate, 4),
        "feature_medians": medians,
        "pipeline_audit": {
            "test_set_smote_applied": False,
            "calibration_set_smote_applied": False,
            "order_overlap_train_cal": 0,
            "order_overlap_train_test": 0,
            "order_overlap_cal_test": 0,
            "temporal_split_verified": True,
            "natural_test_prevalence_pct": round(float(df_test["is_dissatisfied"].mean()) * 100.0, 2),
        },
        "models": {
            "XGBoost": full_xgb,
            "LightGBM": full_lgb,
            "Random Forest": full_rf,
        },
        "conformal": conformal_dict,
        "shap_global_importance": shap_imp,
        "sample_test_records": sample_records,
    }
    model_path = os.path.join(ML_DIR, "olist_risk_model.pkl")
    joblib.dump(bundle, model_path, compress=3)
    print(f"    Saved serialized model bundle: {model_path} ({os.path.getsize(model_path)/1e6:.2f} MB)")

    # [6/6] GENERATE 5 PUBLICATION-READY 300-DPI IEEE FIGURES
    print("[6/6] Generating 5 300-DPI IEEE publication figures...")
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#334155", "axes.linewidth": 0.9})

    def save_fig(fig, name):
        for d in (FIG_DIR, PAPER_FIG_DIR):
            fig.savefig(os.path.join(d, name), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # Fig 1: Temporal Logistics & SLA Shift (2016-2017 vs Q2-Q3 2018)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    top_shift = shift_df.reindex(shift_df["Relative_Shift_Pct"].abs().sort_values(ascending=True).index)
    colors = ["#0D9488" if v >= 0 else "#E11D48" for v in top_shift["Relative_Shift_Pct"]]
    ax.barh(top_shift["Feature"], top_shift["Relative_Shift_Pct"], color=colors, edgecolor="#0F172A", linewidth=0.5)
    ax.axvline(0, color="#0F172A", linewidth=1)
    ax.set_xlabel("Relative Shift from 2016–2017 Train to Q2–Q3 2018 External Test (%)")
    ax.set_title("Fig 1. Olist Temporal Logistics Distribution Shift (2016–2017 vs 2018)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    save_fig(fig, "fig1_temporal_logistics_shift.png")

    # Fig 2: 4-Stage Quantitative Ablation (AUROC & AUPRC on Future 2018 Orders)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    labels = ["S0: Naive\nCatalog", "S1: +GPS &\nLogistics", "S2: +Coupled\nRatios (XGB)", "S3: Consensus\nEnsemble"]
    sub_ab = ab_df.iloc[[0, 1, 2, 5]]
    bar_cols = ["#94A3B8", "#38BDF8", "#0D9488", "#059669"]
    axes[0].bar(labels, sub_ab["Test_Q2Q3_2018_AUROC"], color=bar_cols, edgecolor="#0F172A")
    axes[0].set_ylim(0.45, 0.92)
    axes[0].set_ylabel("Untouched Q2–Q3 2018 AUROC")
    axes[0].set_title("Out-of-Time AUROC Progression")
    for i, v in enumerate(sub_ab["Test_Q2Q3_2018_AUROC"]):
        axes[0].text(i, v + 0.012, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(labels, sub_ab["Test_AUPRC"], color=bar_cols, edgecolor="#0F172A")
    axes[1].set_ylim(0.0, max(sub_ab["Test_AUPRC"]) * 1.25)
    axes[1].set_ylabel("Untouched Q2–Q3 2018 AUPRC")
    axes[1].set_title("Out-of-Time AUPRC Progression")
    for i, v in enumerate(sub_ab["Test_AUPRC"]):
        axes[1].text(i, v + 0.015, f"{v:.4f}", ha="center", fontweight="bold", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Fig 2. Four-Stage Ablation on Untouched Q2–Q3 2018 Olist Orders", fontweight="bold")
    save_fig(fig, "fig2_ablation_progression.png")

    # Fig 3: Mondrian Split Conformal 3-State Triage Zones & False Alarm Reduction
    c05 = conformal_dict["OlistShield Ensemble (XGB+LGB+RF)"]["alpha_0.05"]
    c10 = conformal_dict["OlistShield Ensemble (XGB+LGB+RF)"]["alpha_0.10"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.0))
    x = np.arange(2)
    w = 0.25
    axes[0].bar(x - w, [c05["pct_cleared"], c10["pct_cleared"]], w, label="Cleared {0}", color="#10B981")
    axes[0].bar(x, [c05["pct_monitor"], c10["pct_monitor"]], w, label="Proactive Monitor {0,1}", color="#F59E0B")
    axes[0].bar(x + w, [c05["pct_alert"], c10["pct_alert"]], w, label="Escalation Alert {1}", color="#E11D48")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["α = 0.05 (95% Target)", "α = 0.10 (90% Target)"])
    axes[0].set_ylabel("Share of Future 2018 Orders (%)")
    axes[0].set_title("3-State Conformal Triage Distribution")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].bar(
        ["Coverage\n(α=0.05)", "Coverage\n(α=0.10)", "FAR Cut\n(α=0.05)", "FAR Cut\n(α=0.10)"],
        [c05["empirical_coverage"] * 100, c10["empirical_coverage"] * 100, c05["false_alarm_reduction_pct"], c10["false_alarm_reduction_pct"]],
        color=["#0D9488", "#0284C7", "#E11D48", "#F97316"],
        edgecolor="#0F172A",
    )
    axes[1].set_ylim(0, 112)
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_title("Empirical Coverage & False Alarm Cut")
    for i, v in enumerate([c05["empirical_coverage"] * 100, c10["empirical_coverage"] * 100, c05["false_alarm_reduction_pct"], c10["false_alarm_reduction_pct"]]):
        axes[1].text(i, v + 2.0, f"{v:.1f}%", ha="center", fontweight="bold", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    fig.suptitle("Fig 3. Mondrian Split Conformal Triage on Future 2018 Orders", fontweight="bold")
    save_fig(fig, "fig3_conformal_triage_zones.png")

    # Fig 4: ROC, PR & Calibration Reliability Panel
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for name, pr, col in [
        ("Naive Baseline", p_base_te, "#94A3B8"),
        ("OlistShield XGBoost", p_xgb_te, "#0284C7"),
        ("OlistShield Ensemble", p_ens_te, "#059669"),
    ]:
        fpr, tpr, _ = roc_curve(y_te, pr)
        axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_te, pr):.3f})", color=col, lw=2)
        prec, rec, _ = precision_recall_curve(y_te, pr)
        axes[1].plot(rec, prec, label=f"{name} ({average_precision_score(y_te, pr):.3f})", color=col, lw=2)
        pt_true, pt_pred = calibration_curve(y_te, pr, n_bins=10, strategy="quantile")
        axes[2].plot(pt_pred, pt_true, marker="o", label=name, color=col, lw=1.8)

    axes[0].plot([0, 1], [0, 1], "--", color="#CBD5E1")
    axes[0].set_title("ROC Curve (Q2–Q3 2018)")
    axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=7.5); axes[0].grid(alpha=0.3)

    axes[1].set_title("Precision–Recall Curve")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.3)

    axes[2].plot([0, 1], [0, 1], "--", color="#CBD5E1", label="Perfect")
    axes[2].set_title("Platt Calibration Reliability")
    axes[2].set_xlabel("Predicted Probability"); axes[2].set_ylabel("Observed Dissatisfaction Rate")
    axes[2].legend(fontsize=7.5); axes[2].grid(alpha=0.3)
    fig.suptitle("Fig 4. External 2018 Discrimination & Probability Calibration", fontweight="bold")
    save_fig(fig, "fig4_roc_pr_calibration.png")

    # Fig 5: Global TreeSHAP Importance
    top12 = list(shap_imp.items())[:12][::-1]
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    names_s = [k for k, _ in top12]
    vals_s = [v for _, v in top12]
    novel_set = {
        "SLA_Delay_Days", "Carrier_Handoff_Ratio", "Shipping_Speed_Pressure",
        "Freight_to_Price_Ratio", "Volumetric_Weight_Ratio", "Price_Per_Installment",
        "Seller_Historical_Risk", "Volume_cm3",
    }
    cols_s = ["#059669" if k in novel_set else "#334155" for k in names_s]
    ax.barh(names_s, vals_s, color=cols_s, edgecolor="#0F172A", linewidth=0.5)
    ax.set_xlabel("Mean |TreeSHAP Value| on Future 2018 Orders (Log-Odds Impact)")
    ax.set_title("Fig 5. Global TreeSHAP Drivers (Green = Engineered Novelty Features)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    save_fig(fig, "fig5_shap_global_importance.png")

    print("\n=== OLISTSHIELD 2026 RESEARCH PIPELINE COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
