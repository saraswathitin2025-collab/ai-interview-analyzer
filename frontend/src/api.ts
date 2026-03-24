import type { AnalyzeResponse } from "./types";

/**
 * Legacy Single-Shot Analytics API
 * POST multipart recording to FastAPI. Uses Vite proxy: `/api` → backend.
 */
export async function analyzeRecording(videoBlob: Blob, filename = "session.webm"): Promise<AnalyzeResponse> {
  const form = new FormData();
  form.append("video", videoBlob, filename);

  const res = await fetch("/api/analyze", {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Analyze failed (${res.status})`);
  }

  return res.json() as Promise<AnalyzeResponse>;
}

/**
 * Granular Interview Session Pipeline APIs
 */

export interface SessionResult {
  session_id: string;
  [key: string]: unknown;
}

export async function startSession(): Promise<SessionResult> {
  const res = await fetch("/api/interview/session/start", { method: "POST" });
  if (!res.ok) throw new Error("Failed to start session");
  return res.json();
}

export async function captureRecording(
  sessionId: string,
  videoBlob: Blob,
  audioBlob?: Blob,
  videoName = "recording.webm",
  audioName = "audio.wav"
): Promise<SessionResult> {
  const form = new FormData();
  form.append("video", videoBlob, videoName);
  if (audioBlob) {
    form.append("audio", audioBlob, audioName);
  }

  const res = await fetch(`/api/interview/session/${sessionId}/capture`, {
    method: "POST",
    body: form,
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Capture failed (${res.status})`);
  }
  return res.json();
}

export type ProcessingStep = "face-detection" | "emotion" | "pose-landmarks" | "speech";

export async function processStep(sessionId: string, step: ProcessingStep, forceRefresh = false): Promise<SessionResult> {
  const res = await fetch(`/api/interview/session/${sessionId}/process/${step}?force_refresh=${forceRefresh}`, {
    method: "POST",
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Step ${step} failed (${res.status})`);
  }
  return res.json();
}

/**
 * Returns sub-scores, emotion, filler_words, speech_rate, and suggestions.
 */
export async function generateReport(sessionId: string, forceRefresh = false): Promise<Record<string, unknown>> {
  const res = await fetch(`/api/interview/session/${sessionId}/report?force_refresh=${forceRefresh}`, {
    method: "POST",
  });

  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `Generate report failed (${res.status})`);
  }
  return res.json();
}

export async function deleteSession(sessionId: string): Promise<SessionResult> {
  const res = await fetch(`/api/interview/session/${sessionId}`, { method: "DELETE" });
  if (!res.ok) throw new Error("Failed to delete session");
  return res.json();
}

