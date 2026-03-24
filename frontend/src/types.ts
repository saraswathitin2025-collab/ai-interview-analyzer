/**
 * Mirrors backend `AnalyzeResponse` (subset typed for the UI).
 */

export interface EmotionBreakdown {
  confident: number;
  nervous: number;
  neutral: number;
  dominant: string;
  confidence: number;
}


export interface VoiceMetrics {
  transcript: string;
  words_per_minute: number;
  filler_count: number;
  filler_ratio: number;
  detected_fillers: Record<string, number>;
  audio_duration_sec: number;
  pauses: Array<{ start: number; end: number; duration: number }>;
  total_pause_sec: number;
}


export interface FaceMetrics {
  frames_analyzed: number;
  face_detection_rate: number;
  eye_contact_rate: number;
  avg_head_yaw_deg: number;
  emotion_breakdown: EmotionBreakdown;
  landmark_stability_score: number;
}

export interface ImprovementSuggestion {
  category: string;
  message: string;
  priority: string;
}

export interface AnalyzeResponse {
  overall_score: number;
  detailed_feedback: string;
  face: FaceMetrics;
  voice: VoiceMetrics;
  suggestions: ImprovementSuggestion[];
  meta: Record<string, unknown>;
}
