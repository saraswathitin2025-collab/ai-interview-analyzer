"""
Assemble the public interview report JSON (confidence, emotion, fillers, speech rate, suggestions).
"""

from __future__ import annotations

from typing import Any

from app.services.scoring import build_suggestions, compute_overall_score


def fer_dominant_to_interview_breakdown(emotion: dict[str, Any]) -> dict[str, Any]:
    """
    Map FER-style label into the 3-way breakdown expected by ``compute_overall_score``.
    """
    dom = str(emotion.get("dominant_emotion", "neutral")).lower()
    scores = emotion.get("scores", {})
    conf = float(scores.get(dom, 0.0))
    
    positive = {"happy", "surprise"}
    negative = {"angry", "fear", "sad", "disgust"}
    if dom in positive:
        return {"confident": 0.55, "nervous": 0.18, "neutral": 0.27, "dominant": "confident", "confidence": conf}
    if dom in negative:
        return {"confident": 0.18, "nervous": 0.55, "neutral": 0.27, "dominant": "nervous", "confidence": conf}
    return {"confident": 0.22, "nervous": 0.22, "neutral": 0.56, "dominant": "neutral", "confidence": conf}



def build_simple_report(
    opencv_face: dict[str, Any],
    mediapipe_pose: dict[str, Any],
    emotion: dict[str, Any],
    voice: dict[str, Any],
) -> dict[str, Any]:
    """
    Build the contract response::

        {
          "confidence_score": number,
          "emotion": str,
          "filler_words": int,
          "speech_rate": float,
          "suggestions": list[str]
        }
    """
    emotion_breakdown = fer_dominant_to_interview_breakdown(emotion)
    face = {
        "face_detection_rate": float(opencv_face.get("face_detection_rate", 0.0)),
        "eye_contact_rate": float(mediapipe_pose.get("eye_contact_rate", 0.0)),
        "landmark_stability_score": float(mediapipe_pose.get("landmark_stability_score", 0.0)),
        "emotion_breakdown": emotion_breakdown,
    }
    confidence = compute_overall_score(face, voice)
    suggestions_objs = build_suggestions(face, voice, confidence)
    messages = [s.message for s in suggestions_objs]

    return {
        "confidence_score": round(float(confidence), 2),
        "emotion": str(emotion.get("dominant_emotion", "neutral")),
        "filler_words": int(voice.get("filler_count", 0)),
        "speech_rate": round(float(voice.get("words_per_minute", 0.0)), 2),
        "pauses": list(voice.get("pauses", [])),
        "total_pause_sec": round(float(voice.get("total_pause_sec", 0.0)), 2),
        "suggestions": messages,
    }

