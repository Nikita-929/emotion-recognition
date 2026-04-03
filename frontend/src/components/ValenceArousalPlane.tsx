"use client";

import { motion } from "framer-motion";
import React from "react";

type Props = {
  valence: number;  // -1 to 1
  arousal: number; // -1 to 1
};

const clamp = (v: number) => Math.max(-1, Math.min(1, v));

export function ValenceArousalPlane({ valence, arousal }: Props) {
  // Clamp inputs to [-1, 1]
  const v = clamp(valence);
  const a = clamp(arousal);

  // Map [-1,1] -> [0,100] percentage inside the plane
  const xPct = ((v + 1) / 2) * 100;     // -1 -> 0%, 1 -> 100%
  const yPct = (1 - (a + 1) / 2) * 100; // -1 -> 100%, 1 -> 0% (screen coords)

  return (
    <div className="w-full max-w-md space-y-2">
      <div className="text-[20px] flex items-center justify-between text-[11px] text-slate-400">
        <span>Valence: {v.toFixed(2)}</span>
        <span>Arousal: {a.toFixed(2)}</span>
      </div>

      <div className="relative aspect-square w-full rounded-2xl border border-slate-800/80 bg-slate-950/90 overflow-hidden">
        {/* Grid background */}
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_center,_rgba(129,140,248,0.18),transparent_60%)]" />
        <div className="absolute inset-0">
          {/* Vertical center line */}
          <div className="absolute inset-y-0 left-1/2 w-px bg-slate-800/80" />
          {/* Horizontal center line */}
          <div className="absolute inset-x-0 top-1/2 h-px bg-slate-800/80" />
        </div>

        {/* Axis labels */}
        <div className="pointer-events-none absolute inset-0 text-[10px] font-medium text-slate-400">
          {/* X-axis label */}
          <div className="absolute left-1/2 -translate-x-1/2 bottom-1.5 flex items-center gap-2">
            <span className="text-[15px] text-slate-500">Valence</span>
            <span className="text-[15px] text-slate-500">(-1 → 1)</span>
          </div>
          {/* Y-axis label */}
          <div className="absolute top-1.5 left-2 flex flex-col items-start gap-0.5">
            <span className="text-[15px] text-slate-500">Arousal</span>
            <span className="text-[15px] text-slate-500">(-1 → 1)</span>
          </div>
        </div>

        {/* Quadrant labels */}
        <div className="pointer-events-none absolute inset-0 text-[10px] font-semibold">
          <span className="absolute top-2 right-2 text-emerald-300">
            Happy / Excited
          </span>
          <span className="absolute top-2 left-2 text-rose-300">
            Angry / Stressed
          </span>
          <span className="absolute bottom-2 left-2 text-sky-300">
            Sad / Depressed
          </span>
          <span className="absolute bottom-2 right-2 text-indigo-300">
            Calm / Relaxed
          </span>
        </div>

        {/* Current state pointer */}
        <motion.div
          className="absolute h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2"
          animate={{
            left: `${xPct}%`,
            top: `${yPct}%`,
          }}
          transition={{ type: "spring", stiffness: 220, damping: 22, mass: 0.7 }}
        >
          <div className="relative h-full w-full">
            {/* Glow ring */}
            <div className="absolute inset-0 rounded-full bg-cyan-400/20 blur-md" />
            {/* Core dot */}
            <div className="relative h-full w-full rounded-full bg-cyan-300 border border-cyan-100 shadow-[0_0_18px_rgba(56,189,248,0.9)]" />
          </div>
        </motion.div>
      </div>
    </div>
  );
}