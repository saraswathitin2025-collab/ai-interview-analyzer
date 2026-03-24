"""
Voice pipeline: Faster-Whisper transcription, WPM, filler-word analysis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Common English fillers (extend for locale / domain)
FILLER_PATTERN = re.compile(
    r"\b("
    r"um|uh|uhm|umm|erm|er|ah|eh|hmm|hm|"
    r"like|you know|basically|actually|sort of|kind of|i mean|right\?"
    r")\b",
    re.IGNORECASE,
)

# Avoid reloading large ASR weights on every request (size/device/key tuple).
_whisper_models: dict[tuple[str, str, str], Any] = {}


def _get_whisper(model_size: str, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    key = (model_size, device, compute_type)
    if key not in _whisper_models:
        _whisper_models[key] = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _whisper_models[key]


def _duration_from_wav(path: Path) -> float:
    try:
        import wave

        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate() or 1
            return frames / float(rate)
    except Exception:
        return 0.0


@dataclass
class VoiceResult:
    transcript: str
    words_per_minute: float
    filler_count: int
    filler_ratio: float
    detected_fillers: dict[str, int]
    audio_duration_sec: float
    language: str
    pauses: list[dict[str, float]]
    total_pause_sec: float


def analyze_audio(
    audio_path: str,
    model_size: str = "base",
    device: str = "cpu",
    compute_type: str = "int8",
) -> VoiceResult:
    """
    Transcribe audio file and compute speaking metrics including filler words and pauses.

    Optimized for speed using lower beam size and VAD filter.
    """
    path = Path(audio_path)
    if not path.is_file():
        return VoiceResult("", 0.0, 0, 0.0, {}, 0.0, "unknown", [], 0.0)

    # beam_size=1 or 2 is optimized for near real-time vs beam_size=5 standard.
    model = _get_whisper(model_size, device, compute_type)
    segments, info = model.transcribe(
        str(path), 
        beam_size=2, 
        vad_filter=False, 
        word_timestamps=True
    )
    
    parts: list[str] = []
    all_words = []
    
    for s in segments:
        parts.append(s.text.strip())
        if s.words:
            all_words.extend(s.words)
            
    transcript = " ".join(p for p in parts if p).strip()
    language = info.language or "unknown"

    duration = float(info.duration or 0.0)
    if duration <= 0.0:
        duration = _duration_from_wav(path)

    words = re.findall(r"\b[\w']+\b", transcript)
    word_count = len(words)
    duration_min = duration / 60.0 if duration > 0 else 0.0
    wpm = (word_count / duration_min) if duration_min > 0 else 0.0

    # Pause detection
    pauses: list[dict[str, float]] = []
    total_pause_sec = 0.0
    pause_threshold = 0.5  # seconds considered a long pause or hesitation

    for i in range(len(all_words) - 1):
        prev_w = all_words[i]
        next_w = all_words[i+1]
        gap = next_w.start - prev_w.end
        if gap >= pause_threshold:
            pauses.append({
                "start": round(float(prev_w.end), 2),
                "end": round(float(next_w.start), 2),
                "duration": round(float(gap), 2)
            })
            total_pause_sec += gap

    fillers_found = FILLER_PATTERN.findall(transcript.lower())
    filler_count = len(fillers_found)
    counts: dict[str, int] = {}
    for f in fillers_found:
        counts[f] = counts.get(f, 0) + 1

    denom = word_count + filler_count
    filler_ratio = (filler_count / denom) if denom > 0 else 0.0

    return VoiceResult(
        transcript=transcript,
        words_per_minute=float(np.clip(wpm, 0.0, 400.0)),
        filler_count=filler_count,
        filler_ratio=float(filler_ratio),
        detected_fillers=counts,
        audio_duration_sec=float(duration),
        language=language,
        pauses=pauses,
        total_pause_sec=float(round(total_pause_sec, 2))
    )


def voice_result_to_dict(v: VoiceResult) -> dict[str, Any]:
    return {
        "transcript": v.transcript,
        "words_per_minute": v.words_per_minute,
        "filler_count": v.filler_count,
        "filler_ratio": v.filler_ratio,
        "detected_fillers": v.detected_fillers,
        "audio_duration_sec": v.audio_duration_sec,
        "language": v.language,
        "pauses": v.pauses,
        "total_pause_sec": v.total_pause_sec,
    }

