import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HollowSpace v2 — Exoplanet Transit Discovery & ML Vetting Workbench",
  description:
    "Mission-agnostic 1D CNN exoplanet transit discovery workbench for NASA Kepler, TESS, and custom light curves with blind BLS/TLS search, 1D Grad-CAM, and pixel diagnostics.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="starfield-bg antialiased selection:bg-sky-500/30 selection:text-sky-200">
        {children}
      </body>
    </html>
  );
}
