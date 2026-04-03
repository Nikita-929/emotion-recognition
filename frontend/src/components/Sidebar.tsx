"use client";

import { History, BrainCircuit } from "lucide-react";
import { motion } from "framer-motion";

const historyItems = [
  { id: 1, label: "Session #001", timestamp: "Today • 14:32" },
  { id: 2, label: "Session #000", timestamp: "Yesterday • 19:05" },
];

export function Sidebar() {
  return (
    <motion.aside
      initial={{ x: -24, opacity: 0 }}
      animate={{ x: 0, opacity: 1 }}
      transition={{ type: "spring", stiffness: 80, damping: 18 }}
      className="hidden lg:flex lg:flex-col w-72 border-r border-slate-800/80 bg-slate-950/60 backdrop-blur-xl"
    >
      <div className="flex items-center gap-2 px-6 pt-6 pb-4 border-b border-slate-800/80">
        <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-500/20 text-indigo-400">
          <BrainCircuit className="h-5 w-5" />
        </div>
        <div>
          <p className="text-sm font-semibold tracking-wide text-slate-100">
            Emotion SNN
          </p>
          <p className="text-xs text-slate-400">Multimodal AI Monitor</p>
        </div>
      </div>

      <div className="px-6 pt-4 pb-2 flex items-center gap-2 text-xs font-medium uppercase tracking-[0.18em] text-slate-500">
        <History className="h-4 w-4" />
        History
      </div>

      <div className="flex-1 overflow-y-auto px-4 pb-4 space-y-2">
        {historyItems.map((item) => (
          <button
            key={item.id}
            className="w-full rounded-xl border border-slate-800/80 bg-slate-900/60 px-3 py-2 text-left
                       hover:border-indigo-500/80 hover:bg-slate-900/90 transition-colors"
          >
            <p className="text-sm font-medium text-slate-100">
              {item.label}
            </p>
            <p className="text-[11px] text-slate-500">{item.timestamp}</p>
          </button>
        ))}
      </div>
    </motion.aside>
  );
}