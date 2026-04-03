 "use client";

import React from "react";
import { useEmotionState } from "@/components/EmotionContext";
import { useEmotionSocket } from "@/components/useEmotionSocket";

export function EmotionBadge() {
  const { emotion } = useEmotionState();
  const { emotion: socketEmotion } = useEmotionSocket();

  const latencyText =
    socketEmotion && typeof socketEmotion.latencyMs === "number"
      ? `${Math.max(0, Math.round(socketEmotion.latencyMs))} ms`
      : "—";

  return (
    <div className="inline-flex items-center gap-2 rounded-full border border-slate-800/80 bg-slate-950/80 px-4 py-1.5 text-xs">
      <span className="h-2 w-2 rounded-full bg-emerald-400 shadow-[0_0_15px_rgba(52,211,153,0.9)]" />
      <span className="text-[22px] font-semibold text-slate-100 tracking-wide">
        {emotion.label}
      </span>
      <span className="text-[20px] text-slate-400 font-bold">
        V {emotion.valence.toFixed(2)} · A {emotion.arousal.toFixed(2)} ·
      </span>
    
    </div>
  );
}

