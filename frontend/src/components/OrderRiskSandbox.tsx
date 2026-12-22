"use client";

import React, { useState, useEffect, useCallback } from "react";
import { OrderField, PredictResponse, runPrediction } from "@/lib/api";

interface OrderRiskSandboxProps {
  schema: OrderField[];
  externalOrder?: Record<string, number> | null;
}

// =========================================================================
// DEMO ORDER PRESETS — Click any button to test all 3 Conformal Triage States
// =========================================================================
const ORDER_PRESETS: Record<string, { name: string; tag: string; values: Record<string, number> }> = {
  cleared: {
    name: "Fast Local SP Delivery",
    tag: "Cleared {0}",
    values: {
      actual_transit_days: 5, promised_sla_days: 22, carrier_handoff_days: 1,
      haversine_km: 65, interstate_route: 0, approval_lag_hours: 1,
      price: 120, freight_value: 14, payment_value: 134, payment_installments: 1,
      items_in_order: 1, is_credit_card: 1, Seller_Historical_Risk: 0.06,
      product_weight_g: 450, product_length_cm: 22, product_height_cm: 10, product_width_cm: 18,
    },
  },
  monitor: {
    name: "Long Interstate Parcel",
    tag: "Monitor {0,1}",
    values: {
      actual_transit_days: 19, promised_sla_days: 21, carrier_handoff_days: 4.5,
      haversine_km: 1450, interstate_route: 1, approval_lag_hours: 10,
      price: 140, freight_value: 34, payment_value: 174, payment_installments: 4,
      items_in_order: 2, is_credit_card: 1, Seller_Historical_Risk: 0.16,
      product_weight_g: 1600, product_length_cm: 35, product_height_cm: 18, product_width_cm: 28,
    },
  },
  alert: {
    name: "Severe SLA Breach & Slow Seller",
    tag: "Escalation Alert {1}",
    values: {
      actual_transit_days: 38, promised_sla_days: 18, carrier_handoff_days: 9,
      haversine_km: 2400, interstate_route: 1, approval_lag_hours: 36,
      price: 95, freight_value: 52, payment_value: 147, payment_installments: 6,
      items_in_order: 3, is_credit_card: 1, Seller_Historical_Risk: 0.36,
      product_weight_g: 4200, product_length_cm: 48, product_height_cm: 26, product_width_cm: 36,
    },
  },
};

// =========================================================================
// CODE FOR THE LIVE CONFORMAL ORDER-RISK TRIAGE SANDBOX
// (Interactive order sliders on left, live PHP -> Python ML Conformal result on right)
// =========================================================================
export default function OrderRiskSandbox({ schema, externalOrder }: OrderRiskSandboxProps) {
  const [features, setFeatures] = useState<Record<string, number>>(ORDER_PRESETS.monitor.values);
  const [alpha, setAlpha] = useState<number>(0.1);
  const [activeTab, setActiveTab] = useState<string>("logistics");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (externalOrder) setFeatures((prev) => ({ ...prev, ...externalOrder }));
  }, [externalOrder]);

  const evaluateOrder = useCallback(async (vals: Record<string, number>, currentAlpha: number) => {
    setLoading(true);
    setError(null);
    try {
      const res = await runPrediction(vals, currentAlpha);
      setResult(res);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not reach PHP API");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = setTimeout(() => evaluateOrder(features, alpha), 200);
    return () => clearTimeout(t);
  }, [features, alpha, evaluateOrder]);

  const visibleFields = schema.filter((f) => f.category === activeTab);
  const triage = result?.conformal_triage;

  const boxStyle =
    triage?.code === "ESCALATION_ALERT"
      ? "bg-rose-50 border-rose-300 text-rose-900"
      : triage?.code === "MONITOR"
      ? "bg-amber-50 border-amber-300 text-amber-900"
      : "bg-emerald-50 border-emerald-300 text-emerald-900";

  const pillStyle =
    triage?.code === "ESCALATION_ALERT"
      ? "bg-rose-600 text-white"
      : triage?.code === "MONITOR"
      ? "bg-amber-500 text-white"
      : "bg-emerald-600 text-white";

  return (
    <section id="sandbox" className="py-16 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-teal-700">
            Interactive Supply-Chain Operations Sandbox
          </span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
            Live 3-State Conformal Order Risk Triage
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            Adjust any Brazilian e-commerce delivery or pricing slider to call our{" "}
            <strong>PHP 8.3 REST API</strong> → <strong>Python Conformal ML + TreeSHAP</strong>.
          </p>
        </div>

        {/* Conformal Alpha Toggle */}
        <div className="flex items-center gap-2 bg-white p-1.5 rounded-xl border border-slate-200 shadow-sm">
          <span className="text-xs font-semibold text-slate-500 px-2">Conformal Guarantee:</span>
          <button
            type="button"
            onClick={() => setAlpha(0.1)}
            className={`px-3 py-1.5 rounded-lg text-xs font-bold transition cursor-pointer ${
              alpha === 0.1 ? "bg-teal-700 text-white" : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            90% (α=0.10)
          </button>
          <button
            type="button"
            onClick={() => setAlpha(0.05)}
            className={`px-3 py-1.5 rounded-lg text-xs font-bold transition cursor-pointer ${
              alpha === 0.05 ? "bg-teal-700 text-white" : "text-slate-600 hover:bg-slate-100"
            }`}
          >
            95% (α=0.05)
          </button>
        </div>
      </div>

      {/* Quick Presets Row */}
      <div className="flex flex-wrap items-center gap-3 mb-6">
        <span className="text-xs font-bold text-slate-500 uppercase">Order Presets:</span>
        {Object.entries(ORDER_PRESETS).map(([k, p]) => (
          <button
            key={k}
            type="button"
            onClick={() => setFeatures((prev) => ({ ...prev, ...p.values }))}
            className="px-4 py-2 rounded-xl bg-white hover:bg-slate-50 border border-slate-200 text-xs font-semibold text-slate-800 shadow-sm flex items-center gap-2 cursor-pointer"
          >
            <span>{p.name}</span>
            <span className="px-2 py-0.5 rounded bg-slate-100 text-slate-600 text-[11px]">{p.tag}</span>
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
        {/* LEFT: Sliders */}
        <div className="lg:col-span-7 bg-white rounded-2xl border border-slate-200 p-6 shadow-sm">
          <div className="flex flex-wrap gap-2 border-b border-slate-100 pb-4 mb-5">
            {[
              { id: "logistics", label: "Delivery & GPS Logistics (6)" },
              { id: "pricing", label: "Pricing & Payment (6)" },
              { id: "product", label: "Parcel & Seller History (7)" },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`px-3.5 py-2 rounded-xl text-xs font-bold transition cursor-pointer ${
                  activeTab === tab.id ? "bg-teal-800 text-white" : "bg-slate-100 text-slate-600 hover:bg-slate-200"
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 max-h-[500px] overflow-y-auto pr-1">
            {visibleFields.map((field) => {
              const val = features[field.key] !== undefined ? features[field.key] : field.default;
              return (
                <div key={field.key} className="p-3.5 rounded-xl bg-slate-50 border border-slate-200/80">
                  <div className="flex justify-between items-baseline mb-1">
                    <label htmlFor={`f-${field.key}`} className="text-xs font-bold text-slate-800">
                      {field.label}
                    </label>
                    <span className="text-sm font-mono font-bold text-teal-700">
                      {val} <span className="text-[11px] text-slate-500">{field.unit}</span>
                    </span>
                  </div>
                  <input
                    id={`f-${field.key}`}
                    type="range"
                    min={field.min}
                    max={field.max}
                    step={field.step}
                    value={val}
                    onChange={(e) => setFeatures((prev) => ({ ...prev, [field.key]: parseFloat(e.target.value) }))}
                    className="w-full accent-teal-600 cursor-pointer"
                  />
                  <div className="text-[11px] text-slate-500 mt-1">Typical: {field.normal}</div>
                </div>
              );
            })}
          </div>
        </div>

        {/* RIGHT: Live Conformal Triage Output */}
        <div className="lg:col-span-5 flex flex-col gap-5">
          {error && <div className="p-4 rounded-xl bg-rose-50 border border-rose-200 text-rose-700 text-sm">{error}</div>}

          <div className={`rounded-2xl border-2 p-6 shadow-sm ${boxStyle}`}>
            <div className="flex items-center justify-between gap-2 mb-3">
              <span className={`px-3 py-1 rounded-full text-xs font-extrabold ${pillStyle}`}>
                {loading ? "Scoring..." : triage?.label || "Loading..."}
              </span>
              <span className="text-xs font-mono font-semibold opacity-80">Set {triage?.set || "..."}</span>
            </div>

            <div className="flex items-baseline gap-3 mt-2">
              <span className="text-4xl font-extrabold font-mono">
                {triage ? `${triage.ensemble_probability_pct.toFixed(2)}%` : "--"}
              </span>
              <span className="text-xs font-medium opacity-80">Dissatisfaction Risk (1–2★)</span>
            </div>

            <p className="mt-3 text-sm leading-relaxed font-medium">{triage?.action || "Connecting to PHP API..."}</p>

            {triage && (
              <div className="mt-4 pt-3 border-t border-black/10 grid grid-cols-2 gap-2 text-xs">
                <div>
                  <span className="opacity-70">Conformal Band:</span>{" "}
                  <strong>{(triage.t_low * 100).toFixed(1)}% – {(triage.t_high * 100).toFixed(1)}%</strong>
                </div>
                <div>
                  <span className="opacity-70">Served via:</span>{" "}
                  <strong>{result?.api_gateway?.served_by || "PHP 8.3 API"}</strong>
                </div>
              </div>
            )}
          </div>

          {result && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                3-Model Calibrated Consensus (27 Features)
              </h3>
              <div className="grid grid-cols-3 gap-2.5">
                {["XGBoost", "LightGBM", "Random Forest"].map((m) => {
                  const p = result.predictions[m];
                  if (!p) return null;
                  return (
                    <div key={m} className="p-3 rounded-xl bg-slate-50 border border-slate-200 text-center">
                      <div className="text-[11px] font-bold text-slate-600">{m}</div>
                      <div className="text-lg font-mono font-extrabold text-slate-900 mt-1">
                        {p.probability_pct.toFixed(1)}%
                      </div>
                      <div className="text-[10px] font-semibold text-slate-500">{p.risk_tier}</div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {result?.logistics_ratios && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                Engineered Supply-Chain Ratios
              </h3>
              <div className="grid grid-cols-2 gap-2.5 text-xs">
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">SLA Delay</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.logistics_ratios.SLA_Delay_Days} days
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">Freight / Price</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {(result.logistics_ratios.Freight_to_Price_Ratio * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">Carrier Handoff / SLA</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {(result.logistics_ratios.Carrier_Handoff_Ratio * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="p-2.5 rounded-lg bg-slate-50 border border-slate-100">
                  <div className="text-slate-500">Speed Pressure</div>
                  <div className="font-mono font-bold text-slate-900 text-sm">
                    {result.logistics_ratios.Shipping_Speed_Pressure} km/d
                  </div>
                </div>
              </div>
            </div>
          )}

          {result?.top_drivers && (
            <div className="bg-white rounded-2xl border border-slate-200 p-5 shadow-sm">
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-500 mb-3">
                Live TreeSHAP Top Order Drivers
              </h3>
              <div className="space-y-2">
                {result.top_drivers.slice(0, 5).map((d) => {
                  const inc = d.shap_value > 0;
                  return (
                    <div key={d.key} className="flex items-center justify-between text-xs py-1.5 border-b border-slate-100 last:border-0">
                      <div>
                        <span className="font-bold text-slate-800">{d.label}</span>
                        <span className="text-slate-500 ml-1.5">({d.value} {d.unit})</span>
                      </div>
                      <span className={`font-mono font-bold px-2 py-0.5 rounded ${inc ? "bg-rose-50 text-rose-700" : "bg-emerald-50 text-emerald-700"}`}>
                        {inc ? "+" : ""}{d.shap_value.toFixed(3)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
