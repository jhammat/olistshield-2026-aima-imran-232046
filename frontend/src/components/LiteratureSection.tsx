"use client";

import React from "react";
import { MetadataResponse } from "@/lib/api";

interface LiteratureSectionProps {
  metadata: MetadataResponse | null;
}

// =========================================================================
// CODE FOR 300-DPI PUBLICATION FIGURES & PEER-REVIEWED LITERATURE
// =========================================================================
const FIGURES = [
  { src: "/figures/fig1_temporal_logistics_shift.png", title: "Fig 1. Temporal Logistics Shift (2016–2017 vs 2018)" },
  { src: "/figures/fig2_ablation_progression.png", title: "Fig 2. Four-Stage Ablation on Untouched 2018 Orders" },
  { src: "/figures/fig3_conformal_triage_zones.png", title: "Fig 3. Split Conformal 3-State Triage & FAR Reduction" },
  { src: "/figures/fig4_roc_pr_calibration.png", title: "Fig 4. ROC, PR & Platt Calibration Curves" },
  { src: "/figures/fig5_shap_global_importance.png", title: "Fig 5. Global TreeSHAP Drivers on Future 2018 Orders" },
];

export default function LiteratureSection({ metadata }: LiteratureSectionProps) {
  const papers = metadata?.literature_review || [];

  return (
    <section id="literature" className="py-16 bg-slate-50 border-t border-slate-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <span className="text-xs font-bold uppercase tracking-wider text-teal-700">
          Publication Assets &amp; Literature Foundation
        </span>
        <h2 className="text-2xl sm:text-3xl font-extrabold text-slate-900 mt-1">
          300-DPI IEEE Paper Figures &amp; Peer-Reviewed References
        </h2>

        <div className="mt-8 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
          {FIGURES.map((fig) => (
            <div key={fig.src} className="bg-white rounded-2xl border border-slate-200 overflow-hidden shadow-sm">
              <img src={fig.src} alt={fig.title} className="w-full h-52 object-contain bg-white p-2" />
              <div className="px-4 py-3 border-t border-slate-100 text-xs font-bold text-slate-800">{fig.title}</div>
            </div>
          ))}
        </div>

        <h3 className="text-lg font-extrabold text-slate-900 mt-12 mb-4">
          Key Base Papers &amp; Supply-Chain Literature ({papers.length} Citations)
        </h3>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {papers.map((p) => (
            <div key={p.id} className="bg-white rounded-xl border border-slate-200 p-4 shadow-sm">
              <div className="flex items-center justify-between gap-2 mb-1">
                <span className="px-2 py-0.5 rounded bg-teal-50 text-teal-700 text-[11px] font-bold">
                  [{p.id}] {p.role}
                </span>
                <span className="text-xs font-mono text-slate-500">{p.year}</span>
              </div>
              <h4 className="text-sm font-bold text-slate-900 mt-1">{p.title}</h4>
              <p className="text-xs text-slate-600 mt-1">{p.authors} · <em>{p.venue}</em></p>
              <p className="text-xs text-slate-700 mt-2 leading-relaxed">{p.finding}</p>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
