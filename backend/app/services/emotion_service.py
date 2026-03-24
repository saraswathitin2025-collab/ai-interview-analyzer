"""
Emotion detection: pretrained **FER** (CNN) when available, otherwise MediaPipe geometry heuristic.

FER labels: anger, disgust, fear, happiness, sadness, surprise, neutral (package normalizes keys).
"""

from __future__ import annotations

import logging
from typing import Any

import cv2
import numpy as np

from app.services.mediapipe_pose import sample_frame_geometry_features

logger = logging.getLogger(__name__)

FER_KEYS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")


def _normalize_fer_emotions(raw: dict[str, float]) -> dict[str, float]:
    """Map fer output keys to short lowercase names."""
    out: dict[str, float] = {}
    for k, v in raw.items():
        lk = k.lower()
        if "anger" in lk or lk == "angry":
            out["angry"] = float(v)
        elif "disgust" in lk:
            out["disgust"] = float(v)
        elif "fear" in lk:
            out["fear"] = float(v)
        elif "happy" in lk or lk == "happiness":
            out["happy"] = float(v)
        elif "sad" in lk:
            out["sad"] = float(v)
        elif "surprise" in lk:
            out["surprise"] = float(v)
        elif "neutral" in lk:
            out["neutral"] = float(v)
    return out


def analyze_emotion_fer(video_path: str, frame_sample_interval: int = 5) -> dict[str, Any]:
    """
    Run FER on sampled RGB frames; average softmax-style scores and pick dominant label.
    """
    try:
        from fer import FER
    except ImportError:
        logger.info("FER not installed; using geometry heuristic for emotion.")
        return analyze_emotion_heuristic(video_path, frame_sample_interval)

    detector = FER(mtcnn=False)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {"dominant_emotion": "unknown", "scores": {}, "backend": "fer", "warning": "Could not open video"}

    idx = 0
    totals: dict[str, float] = {k: 0.0 for k in FER_KEYS}
    n = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_sample_interval != 0:
            idx += 1
            continue
        idx += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = detector.detect_emotions(rgb)
        if not faces:
            continue
        emotions = _normalize_fer_emotions(faces[0].get("emotions", {}))
        for k in FER_KEYS:
            totals[k] += emotions.get(k, 0.0)
        n += 1

    cap.release()

    if n == 0:
        return analyze_emotion_heuristic(video_path, frame_sample_interval)

    avg = {k: totals[k] / n for k in FER_KEYS}
    dominant = max(avg, key=avg.get)
    return {"dominant_emotion": dominant, "scores": avg, "backend": "fer", "frames_evaluated": n}


def analyze_emotion_heuristic(video_path: str, frame_sample_interval: int = 5) -> dict[str, Any]:
    """
    Lightweight fallback: map mean smile / brow / mouth openness proxies to FER-like labels.
    """
    feats = sample_frame_geometry_features(video_path, frame_sample_interval)
    if feats is None:
        return {
            "dominant_emotion": "neutral",
            "scores": {k: 1.0 / len(FER_KEYS) for k in FER_KEYS},
            "backend": "geometry_heuristic",
            "warning": "No face geometry sampled",
        }

    smile = feats["smile"]
    brow = feats["brow"]
    mar = feats["mar"]

    scores = {
        "angry": max(0.0, brow - 0.35) * 1.2,
        "disgust": 0.05,
        "fear": max(0.0, brow + mar * 0.5 - 0.5),
        "happy": max(0.0, smile + 0.2),
        "sad": max(0.0, 0.35 - smile) * 0.9,
        "surprise": max(0.0, mar - 0.25) * 0.8,
        "neutral": 0.25 + max(0.0, 0.15 - abs(smile) - brow * 0.2),
    }
    ssum = sum(scores.values()) or 1.0
    scores = {k: scores[k] / ssum for k in FER_KEYS}
    dominant = max(scores, key=scores.get)
    return {"dominant_emotion": dominant, "scores": scores, "backend": "geometry_heuristic"}
