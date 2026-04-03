"use client";

import { useCallback, useEffect, useRef, useState } from "react";

const WS_URL = "ws://localhost:8000/ws/emotion";

type EmotionPayload = {
  label: string;
  valence: number;
  arousal: number;
  latencyMs?: number;
  bbox?: [number, number, number, number];
};

/**
 * Custom hook for connecting to the emotion WebSocket backend.
 *
 * - Opens a WebSocket to ws://localhost:8000/ws/emotion
 * - Maintains latest emotion data in React state
 * - Returns a sendData function for pushing binary/image/audio data
 */
export function useEmotionSocket(
  // Optional, currently unused; kept to match existing call sites
  _videoRef?: React.RefObject<HTMLVideoElement | null>
) {
  const [emotion, setEmotion] = useState<EmotionPayload | null>(null);
  const socketRef = useRef<WebSocket | null>(null);

  useEffect(() => {
    if (typeof window === "undefined") return;

    const ws = new WebSocket(WS_URL);
    ws.binaryType = "blob";
    socketRef.current = ws;

    ws.onopen = () => {
      // Connection established; you can optionally handle side-effects here
      console.log("WebSocket connected to", WS_URL);
    };

    ws.onmessage = (event: MessageEvent) => {
      try {
        const data = JSON.parse(event.data);
        
        // Map backend keys to frontend expected keys
        const label = data.label;
        const valence = data.valence;
        const arousal = data.arousal;
        const bboxData = data.box;

        if (
          typeof label === "string" &&
          typeof valence === "number" &&
          typeof arousal === "number"
        ) {
          const bbox =
            Array.isArray(bboxData) && bboxData.length === 4
              ? (bboxData as [number, number, number, number])
              : undefined;

          setEmotion({
            label,
            valence,
            arousal,
            bbox,
          });
        }
      } catch {
        // Ignore malformed messages or non-JSON connection status messages
      }
    };

    ws.onclose = () => {
      console.log("WebSocket disconnected from", WS_URL);
      socketRef.current = null;
    };

    return () => {
      if (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING) {
        ws.close();
      }
      socketRef.current = null;
    };
  }, []);

  const sendData = useCallback(
    (data: Blob | ArrayBuffer | Uint8Array, withTimestamp: boolean = true) => {
      const ws = socketRef.current;
      if (!ws || ws.readyState !== WebSocket.OPEN) return;

      const sentAt = withTimestamp ? Date.now() : undefined;

      // For binary data, we can't attach metadata directly, so we send the
      // timestamp as a small JSON text message immediately before.
      if (data instanceof Blob || data instanceof ArrayBuffer || data instanceof Uint8Array) {
        if (sentAt !== undefined) {
          ws.send(JSON.stringify({ sentAt }));
        }

        if (data instanceof Blob) {
          console.log("Sending frame size:", data.size);
          ws.send(data);
        } else if (data instanceof ArrayBuffer) {
          ws.send(data);
        } else {
          ws.send(data.buffer);
        }
      }
    },
    []
  );

  return { emotion, sendData };
}
