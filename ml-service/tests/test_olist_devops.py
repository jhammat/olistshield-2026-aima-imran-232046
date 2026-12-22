import os
import unittest
import joblib
import pandas as pd

from app import app, LITERATURE_REVIEW
from utils import calculate_order_risk_tier, compute_logistics_ratios, conformal_order_triage

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get(
    "DATA_DIR",
    os.path.join(BASE_DIR, "data")
    if os.path.isdir(os.path.join(BASE_DIR, "data"))
    else os.path.abspath(os.path.join(BASE_DIR, "..", "data")),
)


class TestOlistShield2026Suite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        cls.bundle = joblib.load(os.path.join(BASE_DIR, "olist_risk_model.pkl"))

    def test_01_risk_tier_and_conformal_order_triage(self):
        self.assertEqual(calculate_order_risk_tier(0.45), "HIGH")
        self.assertEqual(calculate_order_risk_tier(0.20), "MODERATE")
        self.assertEqual(calculate_order_risk_tier(0.05), "LOW")
        with self.assertRaises(ValueError):
            calculate_order_risk_tier(1.4)

        c = conformal_order_triage(0.04, t_low=0.08, t_high=0.25)
        m = conformal_order_triage(0.15, t_low=0.08, t_high=0.25)
        a = conformal_order_triage(0.65, t_low=0.08, t_high=0.25)
        self.assertEqual(c["code"], "CLEARED")
        self.assertEqual(m["code"], "MONITOR")
        self.assertEqual(a["code"], "ESCALATION_ALERT")

    def test_02_coupled_supply_chain_ratios(self):
        ratios = compute_logistics_ratios({
            "price": 100.0, "freight_value": 40.0, "payment_value": 140.0, "payment_installments": 2,
            "product_weight_g": 1000, "product_length_cm": 20, "product_height_cm": 10, "product_width_cm": 25,
            "haversine_km": 1000, "promised_sla_days": 20, "carrier_handoff_days": 5, "actual_transit_days": 28,
        })
        self.assertAlmostEqual(ratios["Freight_to_Price_Ratio"], 0.40, places=3)
        self.assertAlmostEqual(ratios["SLA_Delay_Days"], 8.0, places=2)
        self.assertAlmostEqual(ratios["Carrier_Handoff_Ratio"], 0.25, places=3)
        self.assertAlmostEqual(ratios["Shipping_Speed_Pressure"], 50.0, places=2)

    def test_03_zero_leakage_and_scale_audit(self):
        audit = self.bundle["pipeline_audit"]
        self.assertFalse(audit["test_set_smote_applied"])
        self.assertFalse(audit["calibration_set_smote_applied"])
        self.assertEqual(audit["order_overlap_train_cal"], 0)
        self.assertEqual(audit["order_overlap_train_test"], 0)
        self.assertEqual(audit["order_overlap_cal_test"], 0)
        self.assertGreaterEqual(self.bundle["n_records_total"], 100000)

    def test_04_ablation_and_conformal_guarantees(self):
        ab = pd.read_csv(os.path.join(DATA_DIR, "ablation_2026_results.csv"))
        base_auc = float(ab.iloc[0]["Test_Q2Q3_2018_AUROC"])
        ens_auc = float(ab[ab["Model"].str.contains("Ensemble")].iloc[0]["Test_Q2Q3_2018_AUROC"])
        self.assertGreater(ens_auc, base_auc + 0.10)

        cf = pd.read_csv(os.path.join(DATA_DIR, "conformal_triage_results.csv"))
        ens05 = cf[(cf["Model"].str.contains("Ensemble")) & (cf["alpha"] == 0.05)].iloc[0]
        ens10 = cf[(cf["Model"].str.contains("Ensemble")) & (cf["alpha"] == 0.10)].iloc[0]
        self.assertGreaterEqual(float(ens05["empirical_coverage"]), 0.93)
        self.assertGreaterEqual(float(ens10["empirical_coverage"]), 0.88)

    def test_05_literature_citations(self):
        self.assertGreaterEqual(len(LITERATURE_REVIEW), 8)
        self.assertTrue(any("brazilian-ecommerce" in c["doi"] for c in LITERATURE_REVIEW))

    def test_06_health_and_metadata_endpoints(self):
        h = self.client.get("/api/health")
        self.assertEqual(h.status_code, 200)
        self.assertEqual(h.get_json()["status"], "ok")

        m = self.client.get("/api/metadata")
        self.assertEqual(m.status_code, 200)
        body = m.get_json()
        self.assertGreaterEqual(body["n_records_total"], 100000)
        self.assertEqual(len(body["sample_test_records"]), 20)

    def test_07_predict_all_three_conformal_zones(self):
        cases = {
            "CLEARED": {
                "price": 120, "freight_value": 14, "payment_value": 134, "payment_installments": 1,
                "items_in_order": 1, "haversine_km": 60, "interstate_route": 0,
                "promised_sla_days": 22, "carrier_handoff_days": 1.0, "actual_transit_days": 5.0,
                "approval_lag_hours": 0.5, "Seller_Historical_Risk": 0.05,
            },
            "ESCALATION_ALERT": {
                "price": 95, "freight_value": 52, "payment_value": 147, "payment_installments": 6,
                "items_in_order": 3, "haversine_km": 2400, "interstate_route": 1,
                "promised_sla_days": 18, "carrier_handoff_days": 9.0, "actual_transit_days": 38.0,
                "approval_lag_hours": 36.0, "Seller_Historical_Risk": 0.42,
            },
        }
        for expected, feats in cases.items():
            res = self.client.post("/api/predict", json={"features": feats, "alpha": 0.10})
            self.assertEqual(res.status_code, 200)
            body = res.get_json()
            self.assertEqual(body["conformal_triage"]["code"], expected)
            self.assertGreater(len(body["top_drivers"]), 0)

    def test_08_predict_batch_2018_cohort(self):
        res = self.client.post("/api/predict-batch", json={"alpha": 0.10})
        self.assertEqual(res.status_code, 200)
        body = res.get_json()
        self.assertEqual(body["total"], 20)
        self.assertIn("triage_counts", body)


if __name__ == "__main__":
    unittest.main()
