# Project folder structure

```
ai-interview-analyzer/
├── README.md                      # Root overview + quick start
├── PROJECT_STRUCTURE.md           # This file
├── backend/
│   ├── README.md                  # API & env notes
│   ├── requirements.txt           # Python dependencies
│   ├── .env.example               # Optional environment template
│   └── app/
│       ├── __init__.py
│       ├── main.py                # FastAPI app + CORS
│       ├── config.py              # pydantic-settings
│       ├── models/
│       │   ├── __init__.py
│       │   └── schemas.py         # Response models
│       ├── routers/
│       │   ├── __init__.py
│       │   └── analyze.py         # POST /api/analyze
│       └── services/
│           ├── __init__.py
│           ├── video_analysis.py  # MediaPipe + head pose + emotion-style buckets
│           ├── voice_analysis.py # Faster-Whisper + fillers + WPM
│           ├── media_extract.py   # Audio demux from video (MoviePy)
│           └── scoring.py         # Overall score + suggestions
└── frontend/
    ├── package.json
    ├── vite.config.ts             # Dev proxy → :8000
    ├── tsconfig.json
    ├── tsconfig.node.json
    ├── index.html
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── api.ts
        ├── types.ts
        ├── styles.css
        ├── vite-env.d.ts
        └── components/
            ├── InterviewRecorder.tsx
            └── ResultsDashboard.tsx
```
