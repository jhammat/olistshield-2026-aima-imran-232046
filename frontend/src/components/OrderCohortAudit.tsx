"use client";

import React, { useEffect, useState } from "react";
import { BatchResponse, runBatchPrediction } from "@/lib/api";

interface OrderCohortAuditProps {
  onSelectOrder: (features: Record<string, number>) => void;
}

// =========================================================================
// CODE FOR UNTOUCHED 2018 FUTURE OLIST ORDER COHORT AUDIT TABLE
// =========================================================================
export default function OrderCohortAudit({ onSelectOrder }: OrderCohortAuditProps) {
  const [batch, setBatch] = useState<BatchResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  const loadBatch = async () => {
    setLoading(true);
    try {
      const res = await runBatchPrediction(0.1);
      setBatch(res);
    } catch {
      // ignore if backend still booting
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { loadBatch(); }, []);

  return (
    <section id="cohort" className="py-16 max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 mb-6">
        <div>
          <span className="text-xs font-bold uppercase tracking-wider text-teal-700">
            Real External Dataset Sample (data/olist_2018_test_sample.csv)
          </span>
          <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
            Untouched Q2–Q3 2018 Olist Orders Batch Audit
          </h2>
          <p className="text-sm text-slate-600 mt-1">
            20 real future Brazilian orders scored live via <code>POST /api/predict-batch</code> on
            PHP 8.3. Click <strong>Inspect</strong> on any order to load it into the sandbox above.
          </p>
        </div>

        <button
          type="button"
          onClick={loadBatch}
          className="px-4 py-2.5 rounded-xl bg-teal-800 hover:bg-teal-700 text-white text-xs font-bold shadow-sm transition cursor-pointer"
        >
          {loading ? "Scoring..." : "Re-Run Batch Audit"}
        </button>
      </div>

      {batch && (
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-5">
          <div className="bg-white rounded-xl border border-slate-200 p-4">
            <div className="text-xs text-slate-500">Cohort Accuracy</div>
            <div className="text-2xl font-mono font-extrabold text-slate-900">{batch.ens_accuracy}%</div>
          </div>
          <div className="bg-emerald-50 rounded-xl border border-emerald-200 p-4">
            <div className="text-xs text-emerald-700">Cleared {"{0}"}</div>
            <div className="text-2xl font-mono font-extrabold text-emerald-800">{batch.triage_counts.CLEARED || 0}</div>
          </div>
          <div className="bg-amber-50 rounded-xl border border-amber-200 p-4">
            <div className="text-xs text-amber-700">Monitor {"{0,1}"}</div>
            <div className="text-2xl font-mono font-extrabold text-amber-800">{batch.triage_counts.MONITOR || 0}</div>
          </div>
          <div className="bg-rose-50 rounded-xl border border-rose-200 p-4">
            <div className="text-xs text-rose-700">Escalation Alert {"{1}"}</div>
            <div className="text-2xl font-mono font-extrabold text-rose-800">{batch.triage_counts.ESCALATION_ALERT || 0}</div>
          </div>
        </div>
      )}

      <div className="overflow-x-auto bg-white rounded-2xl border border-slate-200 shadow-sm">
        <table className="min-w-full text-left text-xs">
          <thead className="bg-slate-50 text-slate-700 border-b border-slate-200">
            <tr>
              <th className="px-4 py-3 font-bold">Order Sample</th>
              <th className="px-4 py-3 font-bold">Route</th>
              <th className="px-4 py-3 font-bold">Actual Review</th>
              <th className="px-4 py-3 font-bold text-center">Price / Distance</th>
              <th className="px-4 py-3 font-bold text-center">SLA Delay</th>
              <th className="px-4 py-3 font-bold text-center">Risk Prob</th>
              <th className="px-4 py-3 font-bold">Conformal Zone</th>
              <th className="px-4 py-3 font-bold text-right">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {(batch?.rows || []).map((row) => (
              <tr key={row.id} className="hover:bg-slate-50">
                <td className="px-4 py-2.5 font-mono font-bold text-slate-900">{row.id}</td>
                <td className="px-4 py-2.5 font-mono text-slate-700">{row.route}</td>
                <td className="px-4 py-2.5">
                  <span className={`px-2 py-0.5 rounded font-semibold ${row.actual_label === 1 ? "bg-rose-100 text-rose-700" : "bg-emerald-100 text-emerald-700"}`}>
                    {row.review_score}★ · {row.actual_text}
                  </span>
                </td>
                <td className="px-4 py-2.5 text-center font-mono">R${row.price} / {row.haversine_km} km</td>
                <td className="px-4 py-2.5 text-center font-mono">{row.sla_delay > 0 ? `+${row.sla_delay}d` : `${row.sla_delay}d`}</td>
                <td className="px-4 py-2.5 text-center font-mono font-bold">{row.ens_prob.toFixed(1)}%</td>
                <td className="px-4 py-2.5 font-semibold">{row.conformal_label}</td>
                <td className="px-4 py-2.5 text-right">
                  <button
                    type="button"
                    onClick={() => {
                      onSelectOrder(row.features);
                      document.getElementById("sandbox")?.scrollIntoView({ behavior: "smooth" });
                    }}
                    className="px-3 py-1 rounded-lg bg-teal-50 hover:bg-teal-100 text-teal-700 font-bold cursor-pointer"
                  >
                    Inspect
                  </button>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
