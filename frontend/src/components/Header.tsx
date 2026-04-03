"use client";

import { Signal, Cpu, Video, Mic2 } from "lucide-react";
import { motion } from "framer-motion";

export function Header() {
  return (
    <motion.header
      initial={{ y: -24, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ type: "spring", stiffness: 90, damping: 16 }}
      className="flex items-center justify-between px-6 py-4 border-b border-slate-800/80 bg-slate-950/60 backdrop-blur-xl"
    >
      <div className="space-y-1">
        <h1 className="text-lg md:text-xl font-semibold tracking-tight text-slate-50">
          Real-time Multimodal Analysis
        </h1>
        <p className="text-xs md:text-sm text-slate-400">
          Spiking Neural Networks decoding emotion from <span className="text-indigo-300">vision</span> and{" "}
          <span className="text-indigo-300">audio</span> streams.
        </p>
      </div>

      <div className="flex items-center gap-3 text-xs text-slate-400">
        <div className="flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-slate-900/80 border border-slate-700/70">
          <Signal className="h-3.5 w-3.5 text-emerald-400" />
          <span className="text-emerald-300 font-medium">Live</span>
        </div>
        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/80 border border-slate-700/70">
          <Cpu className="h-3.5 w-3.5 text-indigo-400" />
          <span>SNN Engine</span>
        </div>
        <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-full bg-slate-900/80 border border-slate-700/70">
          <Video className="h-3.5 w-3.5 text-sky-400" />
          <Mic2 className="h-3.5 w-3.5 text-rose-400" />
          <span>Visual + Audio</span>
        </div>
      </div>
    </motion.header>
  );
}