import { useState } from "react";
import { startSession, captureRecording, processStep, generateReport } from "./api";
import { InterviewRecorder } from "./components/InterviewRecorder";
import { ResultsDashboard } from "./components/ResultsDashboard";
import type { AnalyzeResponse } from "./types";

export default function App() {
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [stepText, setStepText] = useState("");
  const [error, setError] = useState<string | null>(null);

  const handleBlob = async (blob: Blob) => {
    setLoading(true);
    setError(null);
    setResult(null);
    
    try {
      setStepText("Starting session...");
      const { session_id } = await startSession();

      setStepText("Uploading recording to server...");
      await captureRecording(session_id, blob);

      setStepText("Analyzing facial cues and presence...");
      await processStep(session_id, "face-detection");

      setStepText("Transcribing speech and detecting pauses...");
      await processStep(session_id, "speech");

      setStepText("Generating final report dashboard...");
      const res = await generateReport(session_id);
      
      setResult(res as unknown as AnalyzeResponse);


    } catch (e) {
      setError(e instanceof Error ? e.message : "Analysis failed");
    } finally {
      setLoading(false);
      setStepText("");
    }
  };


  return (
    <div className="app">
      <header className="hero">
        <h1>AI Interview Analyzer</h1>
        <p className="lede">
          Face mesh, head pose (eye-contact proxy), emotion-style signals, Whisper transcription, filler words, and a scored dashboard — all from one short recording.
        </p>
      </header>
      <main className="layout">
        <InterviewRecorder onRecorded={handleBlob} disabled={loading} />
        <ResultsDashboard data={result} loading={loading} stepText={stepText} error={error} />
      </main>

      <footer className="footer muted">
        <small>Backend: FastAPI · OpenCV · MediaPipe · Faster-Whisper · Frontend: React + Vite</small>
      </footer>
    </div>
  );
}
