import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "OlistShield 2026 · Conformal E-Commerce Delivery & Dissatisfaction Triage",
  description:
    "End-to-End DevOps & Research Capstone by Aima Imran (232046, BSSE 7B) on the Olist Brazilian E-Commerce Dataset (~109,362 Order Items).",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
