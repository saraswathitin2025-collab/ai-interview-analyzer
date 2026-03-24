"""
Composite interview score (0–100) and rule-based improvement suggestions.
"""

from __future__ import annotations

from typing import Any

from app.models.schemas import AnalyzeResponse, EmotionBreakdown, FaceMetrics, ImprovementSuggestion, VoiceMetrics


def _clamp(x: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, x)))


def compute_overall_score(face: dict[str, Any], voice: dict[str, Any]) -> float:
    """
    Weight sub-scores. Tunable weights for product UX.

    - Eye contact and face presence: communication trust
    - Emotion balance: more confident vs nervous helps
    - Voice: WPM in target band, low fillers
    """
    eye = float(face.get("eye_contact_rate", 0.0))
    presence = float(face.get("face_detection_rate", 0.0))
    stab = float(face.get("landmark_stability_score", 50.0)) / 100.0

    emb = face.get("emotion_breakdown", {})
    conf_frac = float(emb.get("confident", 0.0))
    nerv_frac = float(emb.get("nervous", 0.0))
    emotion_score = _clamp((conf_frac - nerv_frac * 0.7 + 0.35) * 100.0)

    # Target ~120–160 WPM for many interview contexts
    wpm = float(voice.get("words_per_minute", 0.0))
    if wpm <= 1.0:
        pace_score = 40.0
    elif wpm < 90:
        pace_score = 55.0 + (wpm / 90.0) * 20.0
    elif wpm <= 170:
        pace_score = 85.0 + min(15.0, (170.0 - abs(wpm - 130.0)) * 0.2)
    else:
        pace_score = _clamp(95.0 - (wpm - 170.0) * 0.35)

    filler_penalty = float(voice.get("filler_ratio", 0.0)) * 80.0
    voice_score = _clamp(85.0 - filler_penalty + (pace_score - 75.0) * 0.4)

    face_block = _clamp(
        eye * 38.0 + presence * 22.0 + stab * 20.0 + emotion_score * 0.2,
    )
    overall = face_block * 0.48 + voice_score * 0.52
    return _clamp(overall)


def build_suggestions(face: dict[str, Any], voice: dict[str, Any], overall: float) -> list[ImprovementSuggestion]:
    """Deterministic hints from thresholds — replace with LLM later if desired."""
    out: list[ImprovementSuggestion] = []

    eye = float(face.get("eye_contact_rate", 0.0))
    if eye < 0.45:
        out.append(
            ImprovementSuggestion(
                category="eye_contact",
                message="Your gaze away from the camera was frequent. Practice addressing the lens like a person.",
                priority="high",
            )
        )

    emb = face.get("emotion_breakdown", {})
    if float(emb.get("nervous", 0.0)) > 0.45:
        out.append(
            ImprovementSuggestion(
                category="presence",
                message="Facial tension or movement suggested nervous energy. Slow your breath and pause between points.",
                priority="high",
            )
        )

    if float(face.get("face_detection_rate", 1.0)) < 0.5:
        out.append(
            ImprovementSuggestion(
                category="framing",
                message="The face was often not centered or visible. Check lighting and stay in frame.",
                priority="medium",
            )
        )

    wpm = float(voice.get("words_per_minute", 0.0))
    if wpm > 0 and wpm < 95:
        out.append(
            ImprovementSuggestion(
                category="pace",
                message="Speaking rate was slow. Rehearse concise bullet answers to sound more confident.",
                priority="medium",
            )
        )
    if wpm > 185:
        out.append(
            ImprovementSuggestion(
                category="pace",
                message="Speaking rate was very fast. Insert short pauses after key claims.",
                priority="medium",
            )
        )

    if float(voice.get("filler_ratio", 0.0)) > 0.08:
        out.append(
            ImprovementSuggestion(
                category="fillers",
                message="Reduce filler words (um, uh, like). Replace with a silent beat — it sounds more assured.",
                priority="high",
            )
        )

    total_pause = float(voice.get("total_pause_sec", 0.0))
    duration = float(voice.get("audio_duration_sec", 0.0))
    if duration > 0 and (total_pause / duration) > 0.15:  # e.g. 15% of time spent pausing
        out.append(
            ImprovementSuggestion(
                category="pauses",
                message="Frequent or long pauses detected. Practice answering with clear bullet points to improve flow.",
                priority="medium",
            )
        )


    if overall >= 80 and not out:
        out.append(
            ImprovementSuggestion(
                category="general",
                message="Strong baseline. Tighten one story with metrics to stand out further.",
                priority="low",
            )
        )
    elif not out:
        out.append(
            ImprovementSuggestion(
                category="general",
                message="Overall solid performance, but work on increasing your vocal energy and maintaining a confident presence.",
                priority="medium",
            )
        )

    return out


def build_detailed_feedback(face: dict[str, Any], voice: dict[str, Any], overall: float) -> str:
    """Generate a combined narrative summary explaining score breakdown."""
    parts = []
    
    if overall >= 85:
        parts.append("Excellent overall delivery.")
    elif overall >= 70:
        parts.append("Solid attempt, though some areas need refinement.")
    else:
        parts.append("Below target range. Focus on foundational communication presence.")

    eye = float(face.get("eye_contact_rate", 0.0))
    if eye >= 0.75:
        parts.append("Your eye contact rate was high, projecting strong confidence.")
    elif eye >= 0.45:
        parts.append("Eye contact was moderate; try keeping your gaze steady on the lens.")
    else:
        parts.append("Low eye contact detected; practice speaking directly to the camera.")

    wpm = float(voice.get("words_per_minute", 0.0))
    if 115 <= wpm <= 165:
        parts.append("Your speaking speed was perfectly paced for clarity.")
    elif wpm > 165:
        parts.append("You spoke relatively fast. Slow down slightly to aid audience absorption.")
    elif wpm > 0:
        parts.append("Your speaking pace was slightly slow. Aim for more energetic delivery.")

    fillers = float(voice.get("filler_ratio", 0.0))
    if fillers <= 0.03:
        parts.append("Fantastic control over filler words.")
    elif fillers > 0.08:
        parts.append("Frequent filler words detected; practice using silence to bridge gaps.")

    return " ".join(parts)


def build_response(face: dict[str, Any], voice: dict[str, Any], meta: dict[str, Any] | None = None) -> AnalyzeResponse:

    """Assemble typed API response from raw service dicts."""
    meta = meta or {}
    emb = face.get("emotion_breakdown", {})
    emotion = EmotionBreakdown(
        confident=float(emb.get("confident", 0.0)),
        nervous=float(emb.get("nervous", 0.0)),
        neutral=float(emb.get("neutral", 0.0)),
        dominant=str(emb.get("dominant", "neutral")),
        confidence=float(emb.get("confidence", 0.0)),
    )


    face_metrics = FaceMetrics(
        frames_analyzed=int(face.get("frames_analyzed", 0)),
        face_detection_rate=float(face.get("face_detection_rate", 0.0)),
        eye_contact_rate=float(face.get("eye_contact_rate", 0.0)),
        avg_head_yaw_deg=float(face.get("avg_head_yaw_deg", 0.0)),
        emotion_breakdown=emotion,
        landmark_stability_score=float(face.get("landmark_stability_score", 0.0)),
    )

    voice_metrics = VoiceMetrics(
        transcript=str(voice.get("transcript", "")),
        words_per_minute=float(voice.get("words_per_minute", 0.0)),
        filler_count=int(voice.get("filler_count", 0)),
        filler_ratio=float(voice.get("filler_ratio", 0.0)),
        detected_fillers=dict(voice.get("detected_fillers", {})),
        audio_duration_sec=float(voice.get("audio_duration_sec", 0.0)),
        pauses=list(voice.get("pauses", [])),
        total_pause_sec=float(voice.get("total_pause_sec", 0.0)),
    )


    overall = compute_overall_score(face, voice)
    suggestions = build_suggestions(face, voice, overall)
    feedback = build_detailed_feedback(face, voice, overall)

    if "warning" in face:
        meta = {**meta, "video_warning": face["warning"]}

    return AnalyzeResponse(
        overall_score=overall,
        detailed_feedback=feedback,
        face=face_metrics,
        voice=voice_metrics,
        suggestions=suggestions,
        meta=meta,
    )

