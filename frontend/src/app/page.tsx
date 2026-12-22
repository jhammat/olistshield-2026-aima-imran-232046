"use client";

import React, { useEffect, useState } from "react";
import Header from "@/components/Header";
import HeroSection from "@/components/HeroSection";
import OrderRiskSandbox from "@/components/OrderRiskSandbox";
import ResearchBenchmarks from "@/components/ResearchBenchmarks";
import OrderCohortAudit from "@/components/OrderCohortAudit";
import LiteratureSection from "@/components/LiteratureSection";
import Footer from "@/components/Footer";
import { fetchHealth, fetchMetadata, MetadataResponse } from "@/lib/api";

// =========================================================================
// MAIN HOME PAGE — Cleanly connects all OlistShield 2026 UI sections
// =========================================================================
export default function HomePage() {
  const [apiOnline, setApiOnline] = useState<boolean>(false);
  const [apiRuntime, setApiRuntime] = useState<string>("PHP 8.3 API");
  const [metadata, setMetadata] = useState<MetadataResponse | null>(null);
  const [selectedOrder, setSelectedOrder] = useState<Record<string, number> | null>(null);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setApiOnline(h?.status === "ok" && h?.ml_connected !== false);
        if (h?.api_runtime) setApiRuntime(h.api_runtime);
      })
      .catch(() => setApiOnline(false));

    fetchMetadata().then((m) => setMetadata(m)).catch(() => {});
  }, []);

  return (
    <div className="min-h-screen flex flex-col">
      <Header apiOnline={apiOnline} apiRuntime={apiRuntime} />
      <main className="flex-1">
        <HeroSection />
        <OrderRiskSandbox schema={metadata?.schema || []} externalOrder={selectedOrder} />
        <ResearchBenchmarks metadata={metadata} />
        <OrderCohortAudit onSelectOrder={(f) => setSelectedOrder(f)} />
        <LiteratureSection metadata={metadata} />
      </main>
      <Footer />
    </div>
  );
}
