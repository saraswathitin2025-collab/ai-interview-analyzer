"""Request/response models for the analyze endpoint."""

from typing import Any

from pydantic import BaseModel, Field


class EmotionBreakdown(BaseModel):
    """Fraction of analyzed frames mapped to each interview-style affect bucket."""

    confident: float = Field(ge=0.0, le=1.0)
    nervous: float = Field(ge=0.0, le=1.0)
    neutral: float = Field(ge=0.0, le=1.0)
    dominant: str
    confidence: float = 0.0



class VoiceMetrics(BaseModel):
    """Speech-derived metrics from Whisper transcript and timing."""

    transcript: str
    words_per_minute: float
    filler_count: int
    filler_ratio: float = Field(ge=0.0, le=1.0)
    detected_fillers: dict[str, int] = Field(default_factory=dict)
    audio_duration_sec: float
    pauses: list[dict[str, float]] = Field(default_factory=list)
    total_pause_sec: float = 0.0



class FaceMetrics(BaseModel):
    """Aggregated computer-vision metrics over sampled frames."""

    frames_analyzed: int
    face_detection_rate: float = Field(ge=0.0, le=1.0)
    eye_contact_rate: float = Field(ge=0.0, le=1.0)
    avg_head_yaw_deg: float
    emotion_breakdown: EmotionBreakdown
    landmark_stability_score: float = Field(ge=0.0, le=100.0)


class ImprovementSuggestion(BaseModel):
    """Actionable feedback item."""

    category: str
    message: str
    priority: str = Field(description="high | medium | low")


class AnalyzeResponse(BaseModel):
    """Full API response for a single interview recording."""

    overall_score: float = Field(ge=0.0, le=100.0)
    detailed_feedback: str = ""
    face: FaceMetrics
    voice: VoiceMetrics
    suggestions: list[ImprovementSuggestion]
    meta: dict[str, Any] = Field(default_factory=dict)

