# AI Interview Analyzer (Face + Voice + Emotion Detection)

Full-stack mock interview analysis: **face / landmarks**, **eye-contact proxy** (head pose), **emotion-style signals** (confident / nervous / neutral from geometry + stability), **voice** (Whisper STT, WPM, filler words), **score** and **suggestions**.

## Architecture

| Layer | Stack |
|--------|--------|
| Frontend | React 18, Vite 5, TypeScript — webcam + mic capture, upload, dashboard |
| Backend | FastAPI, OpenCV, MediaPipe Face Mesh, Faster-Whisper |
| ML / CV | Landmark geometry + head pose (no heavy emotion CNN by default — swap-in ready) |

See [backend/README.md](backend/README.md) for API details and model notes.

## Quick start

### Backend

```bash
cd backend
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Ensure the API is on `http://localhost:8000` (proxy configured in Vite).

## Features

1. Video + audio capture  
2. Face detection & MediaPipe landmarks  
3. Emotion-style labels: confident / nervous / neutral (geometry + temporal stability)  
4. Speech-to-text (Whisper), speaking speed (WPM), filler-word counts  
5. Eye-contact rate from head-pose alignment with camera  
6. Composite interview score  
7. Improvement suggestions  
8. Results dashboard  
9. Detailed narrative feedback summaries  
10. Confidence rate aggregates and sub-score metrics  


## License

MIT — use and modify for learning or products.
