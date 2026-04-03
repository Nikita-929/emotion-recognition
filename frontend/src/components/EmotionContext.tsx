 "use client";

import React, { createContext, useContext, useState } from "react";

type EmotionState = {
  label: string;
  valence: number;
  arousal: number;
};

type EmotionContextValue = {
  emotion: EmotionState;
  setEmotion: (e: EmotionState) => void;
};

const EmotionContext = createContext<EmotionContextValue | undefined>(
  undefined
);

const DEFAULT_STATE: EmotionState = {
  label: "NEUTRAL",
  valence: 0,
  arousal: 0,
};

export function EmotionProvider({ children }: { children: React.ReactNode }) {
  const [emotion, setEmotion] = useState<EmotionState>(DEFAULT_STATE);

  return (
    <EmotionContext.Provider value={{ emotion, setEmotion }}>
      {children}
    </EmotionContext.Provider>
  );
}

export function useEmotionState() {
  const ctx = useContext(EmotionContext);
  if (!ctx) {
    throw new Error("useEmotionState must be used within EmotionProvider");
  }
  return ctx;
}
