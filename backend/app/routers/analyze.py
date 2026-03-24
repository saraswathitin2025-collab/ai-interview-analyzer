"""
Analyze endpoint: accept recorded interview media, run CV + ASR pipelines, return scored JSON.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import cv2
from fastapi import APIRouter, File, HTTPException, UploadFile

from app.config import get_settings
from app.services.media_extract import extract_audio_wav_from_video
from app.services.scoring import build_response
from app.services.video_analysis import analyze_video
from app.services.voice_analysis import analyze_audio, voice_result_to_dict

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["analyze"])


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


@router.post("/analyze")
async def analyze_recording(
    video: UploadFile = File(..., description="Interview recording (WebM/MP4 with or without audio)"),
    audio: UploadFile | None = File(None, description="Optional separate audio track"),
):
    """
    Upload a mock interview capture. The backend samples video for face / pose / emotion-style cues,
    runs Whisper on extracted or supplied audio, and returns scores plus suggestions.
    """
    settings = get_settings()
    suffix_video = Path(video.filename or "recording.webm").suffix or ".webm"
    suffix_audio = Path(audio.filename or "audio.wav").suffix if audio else ".wav"

    tmp_dir = tempfile.mkdtemp(prefix="aia_")
    video_path = os.path.join(tmp_dir, f"upload_video{suffix_video}")
    audio_path = os.path.join(tmp_dir, f"upload_audio{suffix_audio}")
    extracted_wav = os.path.join(tmp_dir, "extracted_16k.wav")

    try:
        raw = await video.read()
        max_bytes = settings.max_upload_mb * 1024 * 1024
        if len(raw) > max_bytes:
            raise HTTPException(status_code=413, detail="Video exceeds configured upload limit")

        with open(video_path, "wb") as f:
            f.write(raw)

        dur = _video_duration_sec(video_path)
        if dur > settings.max_video_duration_sec:
            raise HTTPException(
                status_code=400,
                detail=f"Video longer than {settings.max_video_duration_sec}s limit",
            )

        audio_for_asr: str | None = None
        if audio is not None:
            abytes = await audio.read()
            if len(abytes) > max_bytes:
                raise HTTPException(status_code=413, detail="Audio exceeds configured upload limit")
            with open(audio_path, "wb") as f:
                f.write(abytes)
            audio_for_asr = audio_path

        if audio_for_asr is None:
            if extract_audio_wav_from_video(video_path, extracted_wav):
                audio_for_asr = extracted_wav

        face_raw = analyze_video(video_path, frame_sample_interval=settings.frame_sample_interval)

        meta: dict = {"whisper_model": settings.whisper_model_size, "video_duration_sec": dur}
        if audio_for_asr is None:
            voice_raw = {
                "transcript": "",
                "words_per_minute": 0.0,
                "filler_count": 0,
                "filler_ratio": 0.0,
                "detected_fillers": {},
                "audio_duration_sec": 0.0,
                "language": "unknown",
            }
            meta["audio_warning"] = "No audio track extracted; upload a separate audio file if needed."
        else:
            vr = analyze_audio(
                audio_for_asr,
                model_size=settings.whisper_model_size,
                device=settings.whisper_device,
                compute_type=settings.whisper_compute_type,
            )
            voice_raw = voice_result_to_dict(vr)

        body = build_response(face_raw, voice_raw, meta=meta)
        return body.model_dump()
    finally:
        try:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except OSError as exc:
            logger.debug("Temp cleanup: %s", exc)
