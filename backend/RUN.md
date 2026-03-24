# Running the FastAPI backend

## 1. Virtual environment (recommended)

**Windows (PowerShell)**

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

**Optional FER emotion model (TensorFlow)**

```powershell
pip install -r requirements-fer.txt
```

If TensorFlow does not support your Python version, skip this line — emotion will use the built-in geometry heuristic.

## 2. Start the server

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- API docs: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- Health: `GET /health`

## 3. Interview flow (REST)

| Step | Method | Path |
|------|--------|------|
| Start session | `POST` | `/api/interview/session/start` |
| Upload recording | `POST` | `/api/interview/session/{session_id}/capture` (multipart `video`, optional `audio`) |
| Face detection (OpenCV) | `POST` | `/api/interview/session/{session_id}/process/face-detection` |
| Emotion (FER or heuristic) | `POST` | `/api/interview/session/{session_id}/process/emotion` |
| Landmarks / pose / eye contact | `POST` | `/api/interview/session/{session_id}/process/pose-landmarks` |
| Speech (Whisper + fillers) | `POST` | `/api/interview/session/{session_id}/process/speech` |
| Final report | `POST` | `/api/interview/session/{session_id}/report` |

Optional: `DELETE /api/interview/session/{session_id}` to remove files.

### Report response shape

```json
{
  "confidence_score": 72.5,
  "emotion": "neutral",
  "filler_words": 4,
  "speech_rate": 128.0,
  "suggestions": ["..."]
}
```

Append `?force_refresh=true` on process/report routes to bypass the in-memory cache.

## 4. Environment variables

Copy `.env.example` to `.env` and adjust (optional):

- `WHISPER_MODEL_SIZE` — default `base` (use `tiny` for speed)
- `WHISPER_DEVICE` — `cpu` or `cuda`
- `FRAME_SAMPLE_INTERVAL` — analyze every Nth frame
- `INTERVIEW_SESSION_DIR` — where session uploads are stored (default: system temp)
