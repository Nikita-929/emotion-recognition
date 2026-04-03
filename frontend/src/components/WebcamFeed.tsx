 "use client";

import React, { useEffect, useRef, useState } from "react";
import * as faceapi from "face-api.js";
import { useEmotionSocket } from "@/components/useEmotionSocket";
import { useEmotionState } from "@/components/EmotionContext";

const VA_MAP: Record<string, { v: number; a: number }> = {
  happy: { v: 0.8, a: 0.6 },
  sad: { v: -0.8, a: -0.4 },
  angry: { v: -0.6, a: 0.8 },
  neutral: { v: 0.0, a: 0.0 },
  disgusted: { v: -0.7, a: 0.3 },
  fearful: { v: -0.5, a: 0.7 },
  surprised: { v: 0.4, a: 0.8 }
};

export function WebcamFeed() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const analyserRef = useRef<AnalyserNode | null>(null);
  const rafRef = useRef<number | null>(null);
  const captureIntervalRef = useRef<number | null>(null);

  const [isRunning, setIsRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const { setEmotion } = useEmotionState();

  // Load face-api models once on mount
  useEffect(() => {
    const loadModels = async () => {
      try {
        await faceapi.nets.tinyFaceDetector.loadFromUri('/models');
        await faceapi.nets.faceExpressionNet.loadFromUri('/models');
        setModelsLoaded(true);
        console.log("face-api models loaded");
      } catch (e) {
        console.error("Failed to load face-api models:", e);
      }
    };
    loadModels();
  }, []);

  // WebSocket hook for sending frames and receiving emotion data
  const { emotion, sendData } = useEmotionSocket();

  const stopMedia = () => {
    if (captureIntervalRef.current !== null) {
      window.clearInterval(captureIntervalRef.current);
      captureIntervalRef.current = null;
    }
    if (rafRef.current !== null) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = null;
    }
    if (analyserRef.current) {
      analyserRef.current.disconnect();
      analyserRef.current = null;
    }
    if (audioCtxRef.current) {
      audioCtxRef.current.close();
      audioCtxRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
    }
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  };

  const drawWaveform = () => {
    const canvas = canvasRef.current;
    const analyser = analyserRef.current;
    if (!canvas || !analyser) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const bufferLength = analyser.fftSize;
    const dataArray = new Uint8Array(bufferLength);

    const draw = () => {
      analyser.getByteTimeDomainData(dataArray);

      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);

      // Background
      ctx.fillStyle = "#020617"; // slate-950
      ctx.fillRect(0, 0, width, height);

      // Neon grid-ish subtle background
      ctx.strokeStyle = "rgba(56,189,248,0.12)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      const gridStep = 16;
      for (let x = 0; x < width; x += gridStep) {
        ctx.moveTo(x, 0);
        ctx.lineTo(x, height);
      }
      for (let y = 0; y < height; y += gridStep) {
        ctx.moveTo(0, y);
        ctx.lineTo(width, y);
      }
      ctx.stroke();

      // Waveform
      ctx.lineWidth = 2;
      ctx.strokeStyle = "rgba(56,189,248,0.95)"; // neon blue
      const glowColor = "rgba(56,189,248,0.6)";

      // Glow
      ctx.save();
      ctx.shadowColor = glowColor;
      ctx.shadowBlur = 12;

      ctx.beginPath();
      const sliceWidth = width / bufferLength;
      let x = 0;
      for (let i = 0; i < bufferLength; i++) {
        const v = dataArray[i] / 128.0;
        const y = (v * height) / 2;

        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
        x += sliceWidth;
      }
      ctx.stroke();
      ctx.restore();

      rafRef.current = requestAnimationFrame(draw);
    };

    draw();
  };

  const startMedia = async () => {
    try {
      setError(null);
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 },
        audio: true,
      });
      streamRef.current = stream;

      // Video
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }

      // Audio waveform
      const audioCtx = new (window.AudioContext ||
        (window as any).webkitAudioContext)();
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      analyserRef.current = analyser;

      drawWaveform();
    } catch (err: any) {
      console.error(err);
      setError(
        "Could not access camera/microphone. Please check permissions and try again."
      );
      setIsRunning(false);
      stopMedia();
    }
  };

  const handleToggle = async () => {
    if (isRunning) {
      setIsRunning(false);
      stopMedia();
    } else {
      setIsRunning(true);
      await startMedia();
    }
  };

  // Unified face detection, drawing, and frame extraction loop
  useEffect(() => {
    if (!isRunning || !modelsLoaded) return;

    const canvas = overlayCanvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    if (!captureCanvasRef.current) {
      captureCanvasRef.current = document.createElement("canvas");
    }
    const captureCanvas = captureCanvasRef.current;

    let frameId: number | null = null;
    let isDetecting = false;
    let lastSendTime = 0;

    const detectFace = async () => {
      if (!isDetecting && video.readyState >= 2) {
        isDetecting = true;
        try {
          // Detect ALL faces and expressions in current video frame
          const detections = await faceapi.detectAllFaces(
            video, 
            new faceapi.TinyFaceDetectorOptions()
          ).withFaceExpressions();

          const { clientWidth, clientHeight } = video;
          
          if (clientWidth > 0 && clientHeight > 0) {
            canvas.width = clientWidth;
            canvas.height = clientHeight;
            ctx.clearRect(0, 0, canvas.width, canvas.height);

            if (detections && detections.length > 0) {
              // Priority: Use the largest/primary face
              const detection = detections[0];
              
              // Draw the local bounding box immediately
              const dims = faceapi.matchDimensions(canvas, video, true);
              const resized = faceapi.resizeResults(detection, dims);
              
              const { x, y, width: w, height: h } = resized.detection.box;
              
              // Calculate blended valence and arousal from all local inference expressions
              const expressions = detection.expressions;
              
              let blendedV = 0;
              let blendedA = 0;
              let topEmotion = "neutral";
              let maxScore = -1;

              for (const [emo, score] of Object.entries(expressions)) {
                if (score > maxScore) {
                  maxScore = score;
                  topEmotion = emo;
                }
                const mapping = VA_MAP[emo] || VA_MAP['neutral'];
                blendedV += score * mapping.v;
                blendedA += score * mapping.a;
              }
              
              // Immediately hydrate local React state so dashboard UI updates!
              setEmotion({
                label: topEmotion.toUpperCase(),
                valence: blendedV,
                arousal: blendedA
              });

              // Determine dynamic color based on continuous valence score
              let color = "#f8fafc"; // Neutral: White/Gray
              if (blendedV > 0.1) {
                color = "#22c55e"; // Positive: Green
              } else if (blendedV < -0.1) {
                color = "#ef4444"; // Negative: Red
              }

              // Apply color and draw bounding box
              ctx.strokeStyle = color;
              ctx.lineWidth = 2;
              ctx.strokeRect(x, y, w, h);

              // Overlay the text powered by purely local inference
              const text = `${topEmotion.toUpperCase()} (V:${blendedV.toFixed(2)} A:${blendedA.toFixed(2)})`;

              ctx.font = "14px system-ui, -apple-system, sans-serif";
              ctx.textBaseline = "bottom";
              const padding = 4;
              const textWidth = ctx.measureText(text).width;
              const boxX = x;
              const boxY = Math.max(0, y - 18);

              // Text background
              ctx.fillStyle = "rgba(0, 0, 0, 0.6)";
              ctx.fillRect(boxX - padding, boxY - 16, textWidth + padding * 2, 18);

              // Text
              ctx.fillStyle = color;
              ctx.fillText(text, boxX, boxY);

              // Throttle sending the cropped face image up to backend (500ms)
              const now = Date.now();
              if (now - lastSendTime > 500) {
                lastSendTime = now;
                
                // Crop original intrinsic dimensions based on detection box
                const origBox = detection.detection.box;
                captureCanvas.width = origBox.width;
                captureCanvas.height = origBox.height;
                const capCtx = captureCanvas.getContext("2d");
                
                if (capCtx) {
                  capCtx.drawImage(
                    video,
                    origBox.x, origBox.y, origBox.width, origBox.height,
                    0, 0, origBox.width, origBox.height
                  );
                  
                  captureCanvas.toBlob(blob => {
                    if (blob) sendData(blob, true);
                  }, "image/jpeg", 0.5);
                }
              }
            } else {
              // Missing detection this specific local frame - clear text just in case
              ctx.clearRect(0, 0, canvas.width, canvas.height);
            }
          }
        } catch (err) {
          console.error("Local face detection error", err);
        }
        isDetecting = false;
      }
      frameId = requestAnimationFrame(detectFace);
    };

    frameId = requestAnimationFrame(detectFace);

    return () => {
      if (frameId !== null) cancelAnimationFrame(frameId);
      // Clean up the overlay when execution stops
      ctx.clearRect(0, 0, canvas.width, canvas.height);
    };
  }, [isRunning, modelsLoaded, setEmotion, sendData]);

  useEffect(() => {
    return () => {
      stopMedia();
    };
  }, []);

  return (
    <div className="w-full max-w-3xl space-y-4 rounded-2xl border border-slate-800/80 bg-slate-950/70 p-4 shadow-[0_0_80px_rgba(15,23,42,0.9)]">
      <div className="flex items-center justify-between gap-3">
        <div>
          <p className="text-sm font-semibold text-slate-50">Webcam Feed</p>
          <p className="text-xs text-slate-400">
            Live video and microphone waveform for real-time analysis.
          </p>
        </div>
        <button
          type="button"
          onClick={handleToggle}
          className={`inline-flex items-center rounded-full px-4 py-1.5 text-xs font-medium transition-colors
            ${
              isRunning
                ? "bg-rose-500/90 text-white hover:bg-rose-400"
                : "bg-emerald-500/90 text-white hover:bg-emerald-400"
            }`}
        >
          {isRunning ? "Stop" : "Start"}
        </button>
      </div>

      {/* Video container */}
      <div className="relative aspect-video w-full overflow-hidden rounded-2xl border border-slate-800/80 bg-slate-900/80">
        <video
          ref={videoRef}
          className="h-full w-full object-cover"
          playsInline
          muted
        />
        <canvas
          ref={overlayCanvasRef}
          className="pointer-events-none absolute inset-0 z-10"
        />
        {!isRunning && (
          <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-slate-950/70">
            <p className="text-xs text-slate-400">
              Click <span className="font-semibold text-emerald-300">Start</span>{" "}
              to enable camera and microphone.
            </p>
          </div>
        )}
      </div>

      {/* Audio waveform */}
      <div className="space-y-1">
        <p className="text-[11px] uppercase tracking-[0.18em] text-slate-500">
          Audio Waveform
        </p>
        <div className="relative h-20 w-full overflow-hidden rounded-xl border border-slate-800/80 bg-slate-950/90">
          <canvas
            ref={canvasRef}
            className="h-full w-full"
            width={600}
            height={80}
          />
        </div>
      </div>

      {error && (
        <p className="text-xs text-rose-400 bg-rose-950/50 border border-rose-800/70 rounded-md px-3 py-2">
          {error}
        </p>
      )}
    </div>
  );
}
