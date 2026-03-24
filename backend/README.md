# AI Interview Analyzer — Backend

## Quick run

See **[RUN.md](RUN.md)** for virtual environment setup, install commands, `uvicorn`, and the interview REST sequence.

## APIs

### Session-based pipeline

| Step | Method | Path |
|------|--------|------|
| 1. Start session | `POST` | `/api/interview/session/start` |
| 2. Capture recording | `POST` | `/api/interview/session/{session_id}/capture` — multipart `video`, optional `audio` |
| 3. Face detection (OpenCV) | `POST` | `/api/interview/session/{session_id}/process/face-detection` |
| 4. Emotion (FER or heuristic) | `POST` | `/api/interview/session/{session_id}/process/emotion` |
| Landmarks / head pose / eye contact | `POST` | `/api/interview/session/{session_id}/process/pose-landmarks` |
| 5. Speech (Whisper + fillers + WPM) | `POST` | `/api/interview/session/{session_id}/process/speech` |
| 6. Report | `POST` | `/api/interview/session/{session_id}/report` |

**Report JSON**

```json
{
  "confidence_score": 0,
  "emotion": "",
  "filler_words": 0,
  "speech_rate": 0,
  "suggestions": []
}
```

Also: `GET /api/interview/session/{session_id}/status`, `DELETE /api/interview/session/{session_id}`.  
Use `?force_refresh=true` on process/report routes to bypass the per-session cache.

### Legacy single-shot

#### `POST /api/analyze`

Multipart `video` (+ optional `audio`). Returns the richer dashboard payload (OpenAPI: `/docs`).

#### `GET /health`

Liveness check.

## Design notes

- **OpenCV** — Haar frontal-face detection in the session `face-detection` step.
- **MediaPipe** — Face Mesh landmarks; **head pose** (`solvePnP`); **eye contact** via yaw/pitch thresholds.
- **Emotion** — **FER** (TensorFlow) when `requirements-fer.txt` is installed; otherwise a **MediaPipe geometry** heuristic mapped to FER-like labels.
- **Speech** — **Faster-Whisper** for offline STT (`speech_recognition` can be added separately if you want cloud engines).

## Configuration

| Variable | Default | Meaning |
|----------|---------|---------|
| `WHISPER_MODEL_SIZE` | `base` | `tiny`, `base`, … |
| `WHISPER_DEVICE` | `cpu` | `cpu` or `cuda` |
| `FRAME_SAMPLE_INTERVAL` | `3` | Process every Nth frame |
| `MAX_VIDEO_DURATION_SEC` | `300` | Max recording length |
| `INTERVIEW_SESSION_DIR` | system temp | Session storage root |

## Dependencies

- **Core:** `pip install -r requirements.txt`
- **FER (optional):** `pip install -r requirements-fer.txt`
