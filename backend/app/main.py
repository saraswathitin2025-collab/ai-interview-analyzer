"""
AI Interview Analyzer — FastAPI entrypoint.

Run: ``uvicorn app.main:app --reload --host 0.0.0.0 --port 8000`` from the ``backend`` directory.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Fix sys.path to allow running from current or parent directories without ModuleNotFoundError
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers.analyze import router as analyze_router
from app.routers.interview import router as interview_router


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="AI Interview Analyzer API",
    description="Face + voice analysis from mock interview recordings. See /docs for OpenAPI.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(analyze_router)
app.include_router(interview_router)


@app.get("/health")
def health():
    """Load balancer / monitoring liveness probe."""
    return {"status": "ok", "service": "ai-interview-analyzer"}


if __name__ == "__main__":
    import uvicorn
    import sys
    from pathlib import Path

    # Fix sys.path to allow running from current or parent directories without ModuleNotFoundError
    current_dir = Path(__file__).resolve().parent
    project_root = current_dir.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

