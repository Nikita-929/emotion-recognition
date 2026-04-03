"use client";

import { WebcamFeed } from "@/components/WebcamFeed";
import { LivePlane } from "@/components/LivePlane";
import { EmotionBadge } from "@/components/EmotionBadge";
import { EmotionProvider } from "@/components/EmotionContext";

export default function Page() {
  return (
    <EmotionProvider>
      <main className="min-h-screen bg-slate-950 text-slate-100 p-6">
        <div className="mb-6">
          <EmotionBadge />
        </div>
        <div className="grid gap-6 md:grid-cols-[minmax(0,2fr)_minmax(0,1.3fr)]">
          <WebcamFeed />
          <LivePlane />
        </div>
      </main>
    </EmotionProvider>
  );
}