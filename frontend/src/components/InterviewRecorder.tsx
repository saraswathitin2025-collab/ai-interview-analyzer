import { useCallback, useRef, useState } from "react";

type Props = {
  onRecorded: (blob: Blob) => void;
  disabled?: boolean;
};

/**
 * Captures webcam + microphone via MediaRecorder (WebM in Chromium/Edge).
 */
export function InterviewRecorder({ onRecorded, disabled }: Props) {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const [previewOn, setPreviewOn] = useState(false);
  const [recording, setRecording] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const stopTracks = useCallback(() => {
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
  }, []);

  const startPreview = async () => {
    setError(null);
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      streamRef.current = stream;
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        await videoRef.current.play();
      }
      setPreviewOn(true);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Could not access camera/mic");
    }
  };

  const stopPreview = () => {
    stopTracks();
    if (videoRef.current) videoRef.current.srcObject = null;
    setPreviewOn(false);
  };

  const startRecording = () => {
    const stream = streamRef.current;
    if (!stream) {
      setError("Start camera preview first.");
      return;
    }
    setError(null);
    chunksRef.current = [];
    const mime = MediaRecorder.isTypeSupported("video/webm;codecs=vp9,opus")
      ? "video/webm;codecs=vp9,opus"
      : MediaRecorder.isTypeSupported("video/webm;codecs=vp8,opus")
        ? "video/webm;codecs=vp8,opus"
        : "video/webm";

    const rec = new MediaRecorder(stream, { mimeType: mime });
    recorderRef.current = rec;
    rec.ondataavailable = (ev) => {
      if (ev.data.size > 0) chunksRef.current.push(ev.data);
    };
    rec.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: mime.split(";")[0] || "video/webm" });
      onRecorded(blob);
      recorderRef.current = null;
    };
    rec.start(200);
    setRecording(true);
  };

  const stopRecording = () => {
    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") rec.stop();
    setRecording(false);
  };

  return (
    <section className="card recorder">
      <h2>Mock interview capture</h2>
      <p className="muted">
        Grant camera and microphone access. Record a short answer (30–90s works well), then stop — analysis runs on the server.
      </p>
      <div className="video-wrap">
        <video ref={videoRef} className="preview" playsInline muted />
      </div>
      <div className="btn-row">
        {!previewOn ? (
          <button type="button" className="btn primary" onClick={startPreview} disabled={disabled}>
            Start camera
          </button>
        ) : (
          <>
            <button type="button" className="btn ghost" onClick={stopPreview} disabled={recording || disabled}>
              Stop camera
            </button>
            {!recording ? (
              <button type="button" className="btn primary" onClick={startRecording} disabled={disabled}>
                Start recording
              </button>
            ) : (
              <button type="button" className="btn danger" onClick={stopRecording}>
                Stop recording
              </button>
            )}
          </>
        )}
      </div>
      {error ? <p className="error">{error}</p> : null}
    </section>
  );
}
