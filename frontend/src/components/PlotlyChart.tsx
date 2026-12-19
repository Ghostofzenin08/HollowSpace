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

export default function PlotlyChart({
  data,
  layout,
  config,
  className = "",
  height = 300,
  onPointClick,
}: PlotlyChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    let active = true;
    let plotlyMod: any = null;
    const el = containerRef.current;
    if (!el) return;

    const mergedLayout = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(9, 14, 28, 0.72)",
      font: { color: "#cbd5e1", family: "ui-sans-serif, system-ui, sans-serif", size: 11 },
      margin: { l: 50, r: 18, t: 36, b: 40 },
      height,
      autosize: true,
      xaxis: {
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zerolinecolor: "rgba(148, 163, 184, 0.2)",
        ...(layout.xaxis || {}),
      },
      yaxis: {
        gridcolor: "rgba(148, 163, 184, 0.12)",
        zerolinecolor: "rgba(148, 163, 184, 0.2)",
        ...(layout.yaxis || {}),
      },
      ...layout,
    };

    const mergedConfig = {
      responsive: true,
      displaylogo: false,
      modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
      ...config,
    };

    import("plotly.js-cartesian-dist-min").then((mod) => {
      if (!active || !containerRef.current) return;
      plotlyMod = mod.default || mod;
      plotlyMod.react(containerRef.current, data, mergedLayout, mergedConfig).then(() => {
        if (!active || !containerRef.current || !onPointClick) return;
        const plotEl = containerRef.current as any;
        plotEl.removeAllListeners?.("plotly_click");
        plotEl.on?.("plotly_click", (evt: any) => {
          const pt = evt?.points?.[0];
          if (pt && typeof pt.x === "number" && typeof pt.y === "number") {
            onPointClick(pt.x, pt.y);
          }
        });
      });
    });

    const ro = new ResizeObserver(() => {
      if (plotlyMod && containerRef.current) {
        plotlyMod.Plots?.resize(containerRef.current);
      }
    });
    ro.observe(el);

    return () => {
      active = false;
      ro.disconnect();
    };
  }, [data, layout, config, height, onPointClick]);

  return <div ref={containerRef} className={`w-full ${className}`} style={{ minHeight: height }} />;
}
