/**
 * api.ts — Connects Aima Imran's Next.js frontend to the Mandatory PHP 8.3 REST API.
 * Auto-detects localhost or AWS EC2 public IP on port 8001 so it works everywhere!
 */

export function getApiBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_API_URL) {
    return process.env.NEXT_PUBLIC_API_URL.replace(/\/$/, "");
  }
  if (typeof window !== "undefined") {
    return `${window.location.protocol}//${window.location.hostname}:8001`;
  }
  return "http://localhost:8001";
}

export interface OrderField {
  key: string;
  label: string;
  unit: string;
  category: string;
  min: number;
  max: number;
  step: number;
  normal: string;
  desc: string;
  default: number;
}

export interface MetadataResponse {
  version: string;
  author: string;
  dataset: string;
  best_model: string;
  n_features: number;
  n_records_total: number;
  n_orders_total: number;
  n_records_train: number;
  n_records_cal: number;
  n_records_test: number;
  schema: OrderField[];
  ablation_2026: Array<Record<string, string | number>>;
  conformal_triage_results: Array<Record<string, string | number>>;
  temporal_shift: Array<Record<string, string | number>>;
  literature_review: Array<{
    id: string;
    authors: string;
    year: number;
    title: string;
    venue: string;
    doi: string;
    role: string;
    finding: string;
  }>;
}

export interface PredictResponse {
  predictions: Record<
    string,
    {
      model: string;
      prediction: number;
      label: string;
      probability: number;
      probability_pct: number;
      risk_tier: string;
    }
  >;
  conformal_triage: {
    set: string;
    code: "CLEARED" | "MONITOR" | "ESCALATION_ALERT";
    label: string;
    action: string;
    color: string;
    alpha: number;
    target_coverage: number;
    empirical_coverage_2018?: number;
    t_low: number;
    t_high: number;
    false_alarm_reduction_pct?: number;
    ensemble_probability_pct: number;
  };
  logistics_ratios: {
    Freight_to_Price_Ratio: number;
    Shipping_Speed_Pressure: number;
    Carrier_Handoff_Ratio: number;
    SLA_Delay_Days: number;
    SLA_Status: string;
    Freight_Burden_Status: string;
    Handoff_Status: string;
  };
  top_drivers: Array<{
    key: string;
    label: string;
    value: number;
    unit: string;
    shap_value: number;
  }>;
  api_gateway?: {
    served_by: string;
    validated_in_php: boolean;
  };
}

export interface BatchResponse {
  total: number;
  ens_accuracy: number;
  triage_counts: Record<string, number>;
  rows: Array<{
    id: string;
    route: string;
    review_score: number;
    actual_label: number;
    actual_text: string;
    price: number;
    haversine_km: number;
    sla_delay: number;
    freight_ratio: number;
    ens_prob: number;
    conformal_code: string;
    conformal_label: string;
    features: Record<string, number>;
  }>;
}

export async function fetchHealth() {
  const res = await fetch(`${getApiBaseUrl()}/api/health`, { cache: "no-store" });
  if (!res.ok) throw new Error("PHP API health check failed");
  return res.json();
}

export async function fetchMetadata(): Promise<MetadataResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/metadata`, { cache: "no-store" });
  if (!res.ok) throw new Error("Failed to load metadata");
  return res.json();
}

export async function runPrediction(features: Record<string, number>, alpha: number): Promise<PredictResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, alpha }),
  });
  if (!res.ok) throw new Error("Prediction request failed");
  return res.json();
}

export async function runBatchPrediction(alpha: number): Promise<BatchResponse> {
  const res = await fetch(`${getApiBaseUrl()}/api/predict-batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ alpha }),
  });
  if (!res.ok) throw new Error("Batch request failed");
  return res.json();
}
