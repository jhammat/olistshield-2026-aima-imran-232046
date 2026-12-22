"use client";

import React from "react";
import { MetadataResponse } from "@/lib/api";

interface ResearchBenchmarksProps {
  metadata: MetadataResponse | null;
}

// =========================================================================
// CODE FOR OUT-OF-TIME 2018 BENCHMARKS & CONFORMAL COVERAGE TABLES
// =========================================================================
export default function ResearchBenchmarks({ metadata }: ResearchBenchmarksProps) {
  const ablationRows = metadata?.ablation_2026 || [];
  const conformalRows = metadata?.conformal_triage_results || [];

  return (
    <section id="benchmarks" className="py-16 bg-white border-y border-slate-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <span className="text-xs font-bold uppercase tracking-wider text-teal-700">
          Strict Temporal Out-of-Time Proof · Zero Test-Set SMOTE · Zero Order Leakage
        </span>
        <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
          2016–2017 Train → Untouched Q2–Q3 2018 External Validation
        </h2>
        <p className="text-sm text-slate-600 mt-2 max-w-3xl">
          Evaluated on <strong>36,543 untouched future order items (31,994 orders)</strong> at natural
          Brazilian e-commerce dissatisfaction prevalence (12.28%). Adding real GPS Haversine distance,
          coupled SLA ratios, and out-of-fold seller reliability beats the naive catalog baseline dramatically.
        </p>

        <div className="mt-8 overflow-x-auto rounded-2xl border border-slate-200 shadow-sm">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-900 text-white">
              <tr>
                <th className="px-4 py-3 font-semibold">Ablation Stage &amp; Model</th>
                <th className="px-4 py-3 font-semibold text-center">Features</th>
                <th className="px-4 py-3 font-semibold text-center">Q1 2018 Cal AUC</th>
                <th className="px-4 py-3 font-semibold text-center">Q2–Q3 2018 Ext AUC</th>
                <th className="px-4 py-3 font-semibold text-center">Test AUPRC</th>
                <th className="px-4 py-3 font-semibold text-center">Test F1</th>
                <th className="px-4 py-3 font-semibold text-center">Brier Score</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {ablationRows.map((row, idx) => {
                const isWinner = String(row.Model || "").includes("Ensemble");
                return (
                  <tr key={idx} className={isWinner ? "bg-emerald-50/70 font-semibold text-slate-900" : "hover:bg-slate-50 text-slate-700"}>
                    <td className="px-4 py-3">
                      {String(row.Pipeline || "")} — <span className="font-bold">{String(row.Model || "")}</span>
                    </td>
                    <td className="px-4 py-3 text-center font-mono">{String(row.Features ?? "")}</td>
                    <td className="px-4 py-3 text-center font-mono">{Number(row.Cal_Q1_2018_AUROC || 0).toFixed(4)}</td>
                    <td className="px-4 py-3 text-center font-mono font-bold text-teal-700">{Number(row.Test_Q2Q3_2018_AUROC || 0).toFixed(4)}</td>
                    <td className="px-4 py-3 text-center font-mono font-bold text-emerald-700">{Number(row.Test_AUPRC || 0).toFixed(4)}</td>
                    <td className="px-4 py-3 text-center font-mono">{Number(row.Test_F1 || 0).toFixed(4)}</td>
                    <td className="px-4 py-3 text-center font-mono">{Number(row.Test_Brier || 0).toFixed(5)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <h3 className="text-lg font-extrabold text-slate-900 mt-12 mb-3">
          Mondrian Split Conformal 3-State Triage Guarantees on Future 2018 Orders
        </h3>
        <div className="overflow-x-auto rounded-2xl border border-slate-200 shadow-sm">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="bg-slate-100 text-slate-800 border-b border-slate-200">
              <tr>
                <th className="px-4 py-3 font-bold">Model</th>
                <th className="px-4 py-3 font-bold text-center">α</th>
                <th className="px-4 py-3 font-bold text-center">Empirical Coverage</th>
                <th className="px-4 py-3 font-bold text-center">Cleared {"{0}"}</th>
                <th className="px-4 py-3 font-bold text-center">Monitor {"{0,1}"}</th>
                <th className="px-4 py-3 font-bold text-center">Alert {"{1}"}</th>
                <th className="px-4 py-3 font-bold text-center">False Alarm Cut</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {conformalRows.slice(0, 6).map((row, idx) => (
                <tr key={idx} className="hover:bg-slate-50 text-slate-700">
                  <td className="px-4 py-3 font-semibold">{String(row.Model || "")}</td>
                  <td className="px-4 py-3 text-center font-mono">{String(row.alpha)}</td>
                  <td className="px-4 py-3 text-center font-mono font-bold text-emerald-700">
                    {(Number(row.empirical_coverage || 0) * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-center font-mono">{Number(row.pct_cleared || 0).toFixed(2)}%</td>
                  <td className="px-4 py-3 text-center font-mono text-amber-700">{Number(row.pct_monitor || 0).toFixed(2)}%</td>
                  <td className="px-4 py-3 text-center font-mono text-rose-700">{Number(row.pct_alert || 0).toFixed(2)}%</td>
                  <td className="px-4 py-3 text-center font-mono font-bold text-rose-600">
                    -{Number(row.false_alarm_reduction_pct || 0).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
