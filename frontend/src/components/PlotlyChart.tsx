"use client";

import React, { useEffect, useRef } from "react";

interface PlotlyChartProps {
  data: any[];
  layout: Record<string, any>;
  config?: Record<string, any>;
  className?: string;
  height?: number;
  onPointClick?: (x: number, y: number) => void;
}

let plotlyLoader: Promise<any> | null = null;
function loadPlotly() {
  if (!plotlyLoader) {
    plotlyLoader = import("plotly.js-cartesian-dist-min").then((mod) => mod.default || mod);
  }
  return plotlyLoader;
}

export default function PlotlyChart({
  data,
  layout,
  config,
  className = "",
  height = 300,
  onPointClick,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const onPointClickRef = useRef(onPointClick);
  onPointClickRef.current = onPointClick;

  useEffect(() => {
    const el = containerRef.current;
    return () => {
      if (el && plotlyLoader) {
        plotlyLoader.then((plotlyMod) => plotlyMod?.purge?.(el)).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    let active = true;
    let plotlyMod: any = null;
    let rafId: number | null = null;
    const el = containerRef.current;
    if (!el) return;

    const bodyFont =
      typeof window !== "undefined"
        ? getComputedStyle(document.body).fontFamily || "ui-sans-serif, system-ui, sans-serif"
        : "ui-sans-serif, system-ui, sans-serif";

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "#0B0D10",
      font: { color: "#9CA3AF", family: bodyFont, size: 11 },
      margin: { l: 52, r: 16, t: 28, b: 40 },
      height,
      autosize: true,
      ...layout,
      xaxis: {
        gridcolor: "#1B2028",
        zerolinecolor: "#2A303C",
        linecolor: "#222730",
        tickfont: { size: 10, color: "#9CA3AF" },
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: "#1B2028",
        zerolinecolor: "#2A303C",
        linecolor: "#222730",
        tickfont: { size: 10, color: "#9CA3AF" },
        ...(layout.yaxis || {}),
      },
    };

    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
      ...config,
    };

    loadPlotly().then((mod) => {
      if (!active || !containerRef.current) return;
      plotlyMod = mod;
      plotlyMod.react(containerRef.current, data, mergedLayout, mergedConfig).then(() => {
        if (!active || !containerRef.current) return;
        const plotEl = containerRef.current as any;
        plotEl.removeAllListeners?.("plotly_click");
        if (onPointClickRef.current) {
          plotEl.on?.("plotly_click", (evt: any) => {
            const pt = evt?.points?.[0];
            if (pt && typeof pt.x === "number" && typeof pt.y === "number") {
              onPointClickRef.current?.(pt.x, pt.y);
            }
          });
        }
      });
    });

    const ro = new ResizeObserver(() => {
      if (rafId !== null) cancelAnimationFrame(rafId);
      rafId = requestAnimationFrame(() => {
        if (plotlyMod && containerRef.current) {
          plotlyMod.Plots?.resize(containerRef.current);
        }
      });
    });
    ro.observe(el);

    return () => {
      active = false;
      if (rafId !== null) cancelAnimationFrame(rafId);
      ro.disconnect();
    };
  }, [data, layout, config, height]);

  return (
    <div
      ref={containerRef}
      className={`w-full rounded border border-[#222730] bg-[#0B0D10] ${className}`}
      style={{ minHeight: height }}
    />
  );
}
