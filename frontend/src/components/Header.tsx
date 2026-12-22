"use client";

import React from "react";

interface HeaderProps {
  apiOnline: boolean;
  apiRuntime: string;
}

// =========================================================================
// CODE FOR THE TOP NAVIGATION HEADER BAR
// (If teacher asks to edit the brand name, student roll number, or links, edit here!)
// =========================================================================
export default function Header({ apiOnline, apiRuntime }: HeaderProps) {
  return (
    <header className="sticky top-0 z-50 bg-white/95 backdrop-blur-md border-b border-slate-200">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 h-16 flex items-center justify-between">
        {/* Brand logo and student subtitle */}
        <a href="#top" className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-teal-600 to-emerald-700 flex items-center justify-center text-white font-extrabold shadow-sm">
            O
          </div>
          <div>
            <span className="text-lg font-extrabold tracking-tight text-slate-900">
              Olist<span className="text-teal-600">Shield 2026</span>
            </span>
            <p className="text-[11px] text-slate-500 leading-none">
              Aima Imran · Roll No. 232046 · BSSE 7B
            </p>
          </div>
        </a>

        {/* Quick section links */}
        <nav className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600">
          <a href="#sandbox" className="hover:text-teal-600 transition-colors">
            Live Order Triage
          </a>
          <a href="#benchmarks" className="hover:text-teal-600 transition-colors">
            2018 Benchmarks
          </a>
          <a href="#cohort" className="hover:text-teal-600 transition-colors">
            Future 2018 Cohort
          </a>
          <a href="#literature" className="hover:text-teal-600 transition-colors">
            Figures &amp; Literature
          </a>
        </nav>

        {/* Live connection badge proving Next.js -> PHP 8.3 API -> Python ML */}
        <div
          className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold border ${
            apiOnline
              ? "bg-emerald-50 text-emerald-700 border-emerald-200"
              : "bg-amber-50 text-amber-700 border-amber-200"
          }`}
        >
          <span
            className={`w-2 h-2 rounded-full ${
              apiOnline ? "bg-emerald-500 animate-pulse" : "bg-amber-500"
            }`}
          />
          <span>{apiOnline ? `${apiRuntime} Live` : "Connecting API..."}</span>
        </div>
      </div>
    </header>
  );
}
