# OlistShield 2026 — End-to-End DevOps & Conformal E-Commerce Risk Triage

**Author:** Aima Imran (`232046`) · **Class:** BSSE 7B · **Institution:** Air University, Islamabad  
**Dataset:** [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (`109,362` delivered order-item records across `95,824` real orders)

---

## Multi-Tech Full-Stack Architecture

```
Next.js 15 UI (:3001)  ──CORS/JSON──▶  PHP 8.3 REST API (:8001)  ──HTTP──▶  Python 3.11 ML Engine (:5001)
                                              │                                       │
                                   data/olist_2018_test_sample.csv           olist_risk_model.pkl
                                   (Validation + Logistics Audit)            (Ensemble + Conformal + TreeSHAP)
```

---

## Key Verified 2026 Research Results (Strict Out-of-Time Split · Zero Test-Set SMOTE)

- **Temporal Protocol:** Train `2016–2017` (`49,443` items) → Conformal Calibration `Q1 2018` (`23,376` items) → Untouched Future Test `Q2–Q3 2018` (`36,543` items, `12.28%` natural dissatisfaction prevalence).
- **4-Stage Ablation on Untouched Q2–Q3 2018 Orders:**
  - Stage 0 Naive Catalog Baseline (10 features): `0.6312` AUROC · `0.2083` AUPRC · `0.10475` Brier
  - Stage 1 + GPS Haversine & Logistics (19 features): `0.7183` AUROC · `0.3287` AUPRC · `0.09600` Brier
  - Stage 2 + 7 Coupled SLA Ratios & OOF Seller Risk (27 features): `0.7321` AUROC · `0.3547` AUPRC · `0.09406` Brier
  - **Stage 3 OlistShield 2026 Consensus Ensemble (XGB+LGB+RF):** **`0.7325` AUROC (`+10.13%`)** · **`0.3574` AUPRC (`+71.6%` rel)** · **`0.09391` Brier**
- **Mondrian Split Conformal 3-State Triage (`Cleared {0}`, `Proactive Monitor {0,1}`, `Escalation Alert {1}`):**
  - $\alpha = 0.05$: **`96.10%` empirical coverage**, **`-96.06%` hard false-alarm reduction**.
  - $\alpha = 0.10$: **`90.36%` empirical coverage**, **`-83.73%` hard false-alarm reduction**.

---

## Quick Start

```bash
cp .env.example .env
docker compose up --build -d
docker compose ps

# Idempotent Ansible container monitoring automation
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml
```
