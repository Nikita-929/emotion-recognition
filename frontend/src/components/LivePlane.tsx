"use client";

import { useEmotionState } from "@/components/EmotionContext";
import { ValenceArousalPlane } from "@/components/ValenceArousalPlane";

export function LivePlane() {
  const { emotion } = useEmotionState();
  return <ValenceArousalPlane valence={emotion.valence} arousal={emotion.arousal} />;
}
