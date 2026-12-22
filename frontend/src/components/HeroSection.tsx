"use client";

import React from "react";

// =========================================================================
// CODE FOR THE HERO BANNER SECTION (Edit headline, student badge, or 4 cards here!)
// =========================================================================
export default function HeroSection() {
  const keyMetrics = [
    { value: "0.7325", label: "Untouched 2018 AUROC", note: "+10.13% over naive catalog baseline", accent: "text-teal-700" },
    { value: "96.10%", label: "Conformal Coverage (α=0.05)", note: "36,543 future Brazilian orders", accent: "text-emerald-700" },
    { value: "-96.1%", label: "Hard False Alarm Cut", note: "3-state abstention stops spam tickets", accent: "text-rose-600" },
    { value: "109,362", label: "Real Olist Order Items", note: "95,824 orders · Zero Test SMOTE", accent: "text-amber-700" },
  ];

  return (
    <section id="top" className="relative overflow-hidden bg-gradient-to-b from-slate-950 via-teal-950 to-slate-900 text-white py-16 lg:py-20">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="inline-flex flex-wrap items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/10 border border-white/15 text-xs font-medium text-slate-200 mb-6">
          <span className="w-2 h-2 rounded-full bg-teal-400" />
          <span>Capstone Research &amp; DevOps Pipeline · Aima Imran (232046, BSSE 7B)</span>
          <span className="text-slate-500">|</span>
          <span className="text-emerald-300">Next.js UI → PHP 8.3 REST API → Python Conformal ML</span>
        </div>

        <h1 className="text-3xl sm:text-5xl font-extrabold tracking-tight leading-tight max-w-4xl">
          Conformalized Supply-Chain &amp;{" "}
          <span className="text-transparent bg-clip-text bg-gradient-to-r from-teal-300 to-emerald-400">
            Early Dissatisfaction Triage
          </span>{" "}
          for Brazilian E-Commerce
        </h1>

        <p className="mt-5 text-base sm:text-lg text-slate-300 max-w-3xl leading-relaxed">
          Trained strictly on <strong>2016–2017 Olist orders (49,443 items)</strong>, calibrated on{" "}
          <strong>Q1 2018 (23,376 items)</strong>, and evaluated on untouched future{" "}
          <strong>Q2–Q3 2018 orders (36,543 items, zero test-set SMOTE)</strong>. Combines real GPS
          Haversine distances, 7 coupled SLA ratios, and <strong>Mondrian Split Conformal Prediction</strong>{" "}
          with live <strong>TreeSHAP</strong> explanations.
        </p>

        <div className="mt-8 flex flex-wrap gap-4">
          <a href="#sandbox" className="px-6 py-3 rounded-xl bg-teal-500 hover:bg-teal-400 text-slate-950 font-bold text-sm shadow-lg transition">
            Launch Live Order Triage →
          </a>
          <a href="#benchmarks" className="px-6 py-3 rounded-xl bg-white/10 hover:bg-white/15 border border-white/20 text-white font-semibold text-sm transition">
            Inspect 2018 Benchmarks
          </a>
        </div>

        <div className="mt-12 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {keyMetrics.map((m) => (
            <div key={m.label} className="rounded-2xl bg-white text-slate-900 p-5 shadow-md border border-slate-100">
              <div className={`text-3xl font-extrabold tracking-tight ${m.accent}`}>{m.value}</div>
              <div className="mt-1 text-sm font-bold text-slate-800">{m.label}</div>
              <div className="mt-1 text-xs text-slate-500">{m.note}</div>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
