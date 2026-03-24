"""
Granular interview APIs: session lifecycle, capture upload, face / emotion / speech steps, final report.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, Query, UploadFile

from app.config import get_settings
from app.services.emotion_service import analyze_emotion_fer
from app.services.media_extract import extract_audio_wav_from_video
from app.services.mediapipe_pose import analyze_mediapipe_pose
from app.services.opencv_face_detection import analyze_opencv_face_detection
from app.services.session_manager import InterviewSession, create_session, delete_session, get_session, require_session
from app.services.voice_analysis import analyze_audio, voice_result_to_dict


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/interview", tags=["interview"])


def _video_duration_sec(path: str) -> float:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0.0
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
    cap.release()
    if fps <= 0:
        return 0.0
    return float(n / fps)


def _ensure_video(session_id: str) -> InterviewSession:
    try:
        s = require_session(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown session_id") from None
    if not s.video_path or not os.path.isfile(s.video_path):
        raise HTTPException(status_code=400, detail="Upload a video first via /capture")
    return s


def _ensure_audio_wav(session) -> str | None:
    settings = get_settings()
    if session.extracted_wav_path and os.path.isfile(session.extracted_wav_path):
        return session.extracted_wav_path
    if session.audio_path and os.path.isfile(session.audio_path):
        session.extracted_wav_path = session.audio_path
        return session.extracted_wav_path
    if session.video_path:
        out = os.path.join(session.work_dir, "extracted_16k.wav")
        if extract_audio_wav_from_video(session.video_path, out):
            session.extracted_wav_path = out
            return out
    return None


@router.post("/session/start")
def start_interview_session():
    """
    1) Start interview session — returns ``session_id`` for subsequent uploads and processing steps.
    """
    s = create_session()
    return {
        "session_id": s.session_id,
        "work_dir": s.work_dir,
        "message": "Session created. POST video to /api/interview/session/{session_id}/capture",
    }


@router.delete("/session/{session_id}")
def end_interview_session(session_id: str):
    """Tear down session storage (optional cleanup after report)."""
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail="Unknown session_id")
    return {"session_id": session_id, "deleted": True}


@router.post("/session/{session_id}/capture")
async def capture_recording(
    session_id: str,
    video: UploadFile = File(..., description="Video stream file (full recording; e.g. WebM from browser MediaRecorder)"),
    audio: UploadFile | None = File(None, description="Optional separate audio if video has no audio track"),
):
    """
    2) Capture video/audio — stores files on the server for this ``session_id``.

    *Streaming note:* Browsers typically POST one multipart file after ``MediaRecorder`` stops.
    For chunked streaming, buffer client-side or extend this route with part uploads.
    """
    settings = get_settings()
    try:
        session = require_session(session_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Unknown session_id") from None

    max_bytes = settings.max_upload_mb * 1024 * 1024
    vbytes = await video.read()
    if len(vbytes) > max_bytes:
        raise HTTPException(status_code=413, detail="Video exceeds upload limit")

    suffix = Path(video.filename or "recording.webm").suffix or ".webm"
    session.video_path = os.path.join(session.work_dir, f"recording{suffix}")
    with open(session.video_path, "wb") as f:
        f.write(vbytes)

    dur = _video_duration_sec(session.video_path)
    if dur > settings.max_video_duration_sec:
        os.remove(session.video_path)
        session.video_path = None
        raise HTTPException(status_code=400, detail=f"Video longer than {settings.max_video_duration_sec}s")

    session.audio_path = None
    session.extracted_wav_path = None
    session.cache.clear()

    if audio is not None:
        abytes = await audio.read()
        if len(abytes) > max_bytes:
            raise HTTPException(status_code=413, detail="Audio exceeds upload limit")
        asuffix = Path(audio.filename or "audio.wav").suffix or ".wav"
        session.audio_path = os.path.join(session.work_dir, f"upload_audio{asuffix}")
        with open(session.audio_path, "wb") as f:
            f.write(abytes)

    return {
        "session_id": session_id,
        "video_saved": True,
        "video_duration_sec": dur,
        "separate_audio": session.audio_path is not None,
    }


@router.post("/session/{session_id}/process/face-detection")
def process_face_detection(session_id: str, force_refresh: bool = Query(False)):
    """
    3) Face detection — OpenCV Haar cascade on sampled frames.
    """
    session = _ensure_video(session_id)
    settings = get_settings()
    key = "opencv_face"

    if not force_refresh and key in session.cache:
        return {"session_id": session_id, **session.cache[key]}

    out = analyze_opencv_face_detection(session.video_path, settings.frame_sample_interval)
    session.cache[key] = out
    return {"session_id": session_id, **out}


@router.post("/session/{session_id}/process/emotion")
def process_emotion(session_id: str, force_refresh: bool = Query(False)):
    """
    4) Emotion detection — FER CNN if installed, else MediaPipe geometry heuristic.
    """
    session = _ensure_video(session_id)
    settings = get_settings()
    key = "emotion"

    if not force_refresh and key in session.cache:
        return {"session_id": session_id, **session.cache[key]}

    out = analyze_emotion_fer(session.video_path, frame_sample_interval=max(4, settings.frame_sample_interval + 1))
    session.cache[key] = out
    return {"session_id": session_id, **out}


@router.post("/session/{session_id}/process/pose-landmarks")
def process_pose_landmarks(session_id: str, force_refresh: bool = Query(False)):
    """
    Optional: MediaPipe landmarks, head pose, eye-contact proxy (used internally by report).
    Exposed for debugging or progressive UI.
    """
    session = _ensure_video(session_id)
    settings = get_settings()
    key = "mediapipe_pose"

    if not force_refresh and key in session.cache:
        return {"session_id": session_id, **session.cache[key]}

    out = analyze_mediapipe_pose(session.video_path, settings.frame_sample_interval)
    session.cache[key] = out
    return {"session_id": session_id, **out}


@router.post("/session/{session_id}/process/speech")
def process_speech(session_id: str, force_refresh: bool = Query(False)):
    """
    5) Speech analysis — Faster-Whisper STT, speaking rate (WPM), filler-word counts.
    """
    session = _ensure_video(session_id)
    settings = get_settings()
    key = "speech"

    if not force_refresh and key in session.cache:
        return {"session_id": session_id, **session.cache[key]}

    wav = _ensure_audio_wav(session)
    if not wav:
        empty = {
            "transcript": "",
            "words_per_minute": 0.0,
            "filler_count": 0,
            "filler_ratio": 0.0,
            "detected_fillers": {},
            "audio_duration_sec": 0.0,
            "language": "unknown",
            "warning": "No audio available; extract failed and no separate upload.",
        }
        session.cache[key] = empty
        return {"session_id": session_id, **empty}

    vr = analyze_audio(
        wav,
        model_size=settings.whisper_model_size,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
    )
    out = voice_result_to_dict(vr)
    session.cache[key] = out
    return {"session_id": session_id, **out}


@router.post("/session/{session_id}/report")
def generate_report(session_id: str, force_refresh: bool = Query(False)):
    """
    6) Generate report — runs (or reuses) face, pose, emotion, speech and returns the summary JSON.

    Response shape::

        {
          "confidence_score": number,
          "emotion": "",
          "filler_words": count,
          "speech_rate": value,
          "suggestions": []
        }
    """
    session = _ensure_video(session_id)
    settings = get_settings()

    key_opencv = "opencv_face"
    key_pose = "mediapipe_pose"
    key_emotion = "emotion"
    key_speech = "speech"

    if force_refresh or key_opencv not in session.cache:
        session.cache[key_opencv] = analyze_opencv_face_detection(
            session.video_path, settings.frame_sample_interval
        )
    if force_refresh or key_pose not in session.cache:
        session.cache[key_pose] = analyze_mediapipe_pose(session.video_path, settings.frame_sample_interval)
    if force_refresh or key_emotion not in session.cache:
        session.cache[key_emotion] = analyze_emotion_fer(
            session.video_path, frame_sample_interval=max(4, settings.frame_sample_interval + 1)
        )
    if force_refresh or key_speech not in session.cache:
        wav = _ensure_audio_wav(session)
        if wav:
            vr = analyze_audio(
                wav,
                model_size=settings.whisper_model_size,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            session.cache[key_speech] = voice_result_to_dict(vr)
        else:
            session.cache[key_speech] = {
                "transcript": "",
                "words_per_minute": 0.0,
                "filler_count": 0,
                "filler_ratio": 0.0,
                "detected_fillers": {},
                "audio_duration_sec": 0.0,
                "language": "unknown",
            }

    from app.services.report_builder import fer_dominant_to_interview_breakdown
    from app.services.scoring import build_response

    emotion_breakdown = fer_dominant_to_interview_breakdown(session.cache[key_emotion])
    face_all = {
        "face_detection_rate": float(session.cache[key_opencv].get("face_detection_rate", 0.0)),
        "eye_contact_rate": float(session.cache[key_pose].get("eye_contact_rate", 0.0)),
        "landmark_stability_score": float(session.cache[key_pose].get("landmark_stability_score", 0.0)),
        "avg_head_yaw_deg": float(session.cache[key_pose].get("avg_head_yaw_deg", 0.0)),
        "frames_analyzed": int(session.cache[key_pose].get("frames_analyzed", 0)),
        "emotion_breakdown": emotion_breakdown,
    }

    report = build_response(face_all, session.cache[key_speech])
    return report



@router.get("/session/{session_id}/status")
def session_status(session_id: str):
    """Inspect uploaded artifacts and which pipeline steps are cached."""
    s = get_session(session_id)
    if not s:
        raise HTTPException(status_code=404, detail="Unknown session_id")
    return {
        "session_id": session_id,
        "has_video": bool(s.video_path and os.path.isfile(s.video_path)),
        "has_separate_audio": bool(s.audio_path and os.path.isfile(s.audio_path)),
        "cached_steps": list(s.cache.keys()),
    }
