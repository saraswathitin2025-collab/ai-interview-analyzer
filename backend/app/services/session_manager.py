"""
In-memory interview sessions with on-disk working directories for uploads and caches.

Sessions store uploaded video/audio paths and per-step analysis results to avoid redundant work
unless ``force_refresh`` is used on process endpoints.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)

_sessions: dict[str, "InterviewSession"] = {}


@dataclass
class InterviewSession:
    """One mock interview capture + optional cached pipeline outputs."""

    session_id: str
    work_dir: str
    created_at: float = field(default_factory=time.time)
    video_path: str | None = None
    audio_path: str | None = None
    extracted_wav_path: str | None = None
    cache: dict[str, Any] = field(default_factory=dict)


def _base_dir() -> str:
    root = os.environ.get("INTERVIEW_SESSION_DIR", os.path.join(tempfile.gettempdir(), "ai_interview_sessions"))
    os.makedirs(root, exist_ok=True)
    return root


def create_session() -> InterviewSession:
    """Allocate a new session id and empty working directory."""
    sid = str(uuid.uuid4())
    work_dir = os.path.join(_base_dir(), sid)
    os.makedirs(work_dir, exist_ok=True)
    session = InterviewSession(session_id=sid, work_dir=work_dir)
    _sessions[sid] = session
    logger.info("Created interview session %s", sid)
    return session


def get_session(session_id: str) -> InterviewSession | None:
    return _sessions.get(session_id)


def delete_session(session_id: str) -> bool:
    """Remove session metadata and delete its working directory."""
    s = _sessions.pop(session_id, None)
    if not s:
        return False
    try:
        shutil.rmtree(s.work_dir, ignore_errors=True)
    except OSError as exc:
        logger.warning("Session dir cleanup failed: %s", exc)
    return True


def require_session(session_id: str) -> InterviewSession:
    s = get_session(session_id)
    if not s:
        raise KeyError(session_id)
    return s
