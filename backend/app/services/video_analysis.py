"""
Video pipeline: face mesh landmarks, head pose, eye-contact proxy, emotion-style buckets.

Emotion labels (confident / nervous / neutral) are derived from geometry + temporal stability,
not a separate deep emotion classifier — see module docstring in README for swap-in options.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import urllib.request
import os
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

def get_face_landmarker():
    path = os.path.join(os.path.dirname(__file__), "face_landmarker.task")
    if not os.path.exists(path):
        url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        urllib.request.urlretrieve(url, path)
    base_options = python.BaseOptions(model_asset_path=path)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
        num_faces=1)
    return vision.FaceLandmarker.create_from_options(options)


# Generic 3D face model (approximate, millimeters) for solvePnP — same convention as common OpenCV demos.
_MODEL_POINTS_3D = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -330.0, -65.0),
        (-225.0, 170.0, -135.0),
        (225.0, 170.0, -135.0),
        (-150.0, -150.0, -125.0),
        (150.0, -150.0, -125.0),
    ],
    dtype=np.float64,
)

# MediaPipe Face Mesh landmark indices matching the 6 points above (nose, chin, eye corners, mouth corners).
_MESH_IDX = dict(nose_tip=1, chin=152, left_eye_outer=263, right_eye_outer=33, mouth_left=291, mouth_right=61)


def _landmark_point(face_landmarks, idx: int, w: int, h: int) -> np.ndarray:
    lm = face_landmarks[idx]
    return np.array([lm.x * w, lm.y * h], dtype=np.float64)


def _head_pose_yaw_pitch(image_points: np.ndarray, focal_length: float, center: tuple[float, float]) -> tuple[float, float]:
    """Return yaw and pitch in degrees (approximate) from solvePnP rotation."""
    cam_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype=np.float64)
    dist = np.zeros((4, 1))
    success, rvec, _tvec = cv2.solvePnP(_MODEL_POINTS_3D, image_points, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not success:
        return 0.0, 0.0
    rot, _ = cv2.Rodrigues(rvec)
    # Euler angles (degrees): sufficient for "facing camera" thresholds
    pitch = math.asin(float(np.clip(-rot[2, 0], -1.0, 1.0)))
    yaw = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
    return math.degrees(yaw), math.degrees(pitch)


def _mouth_smile_ratio(face_landmarks, w: int, h: int) -> float:
    """Higher when mouth corners are raised relative to lip center (smile proxy)."""
    left_m = face_landmarks[_MESH_IDX["mouth_left"]]
    right_m = face_landmarks[_MESH_IDX["mouth_right"]]
    upper_inner = face_landmarks[13]
    lower_inner = face_landmarks[14]
    mx = (left_m.x + right_m.x) / 2 * w
    my = (left_m.y + right_m.y) / 2 * h
    lip_mid_y = (upper_inner.y + lower_inner.y) / 2 * h
    corner_y = (left_m.y + right_m.y) / 2 * h
    mouth_width = math.hypot((right_m.x - left_m.x) * w, (right_m.y - left_m.y) * h) + 1e-6
    # Corners above lip mid → positive smile signal
    raise_signal = (lip_mid_y - corner_y) / mouth_width
    return float(np.clip(raise_signal * 2.5, -1.0, 1.0))


def _brow_tension(face_landmarks, w: int, h: int) -> float:
    """Proxy for raised / knit brows (stress)."""
    l_brow = face_landmarks[66]
    r_brow = face_landmarks[296]
    l_eye = face_landmarks[159]
    r_eye = face_landmarks[386]
    d_l = abs(l_brow.y - l_eye.y) * h
    d_r = abs(r_brow.y - r_eye.y) * h
    eye_dist = math.hypot((r_eye.x - l_eye.x) * w, (r_eye.y - l_eye.y) * h) + 1e-6
    return float((d_l + d_r) / (2 * eye_dist))


def _mar(face_landmarks, w: int, h: int) -> float:
    """Mouth aspect ratio — openness."""
    upper = face_landmarks[13]
    lower = face_landmarks[14]
    left_c = face_landmarks[61]
    right_c = face_landmarks[291]
    vertical = math.hypot((upper.x - lower.x) * w, (upper.y - lower.y) * h)
    horizontal = math.hypot((right_c.x - left_c.x) * w, (right_c.y - left_c.y) * h) + 1e-6
    return vertical / horizontal


@dataclass
class FrameFeatures:
    yaw: float
    pitch: float
    smile: float
    brow: float
    mar: float
    nose_xy: np.ndarray


def _classify_frame(f: FrameFeatures, jitter: float) -> tuple[str, float]:
    """
    Map continuous features to a 3-way label for this frame with confidence scores.

    jitter: std dev of nose x/y in recent window — high → nervous weight.
    """
    confident_score = max(0.0, f.smile) * 1.2 + max(0.0, 1.0 - abs(f.yaw) / 25.0)
    nervous_score = f.brow * 0.9 + min(1.0, jitter * 8.0) + min(1.0, f.mar * 1.5)
    neutral_score = 0.35

    scores = {
        "confident": float(np.clip(confident_score, 0.0, 2.0)),
        "nervous": float(np.clip(nervous_score, 0.0, 2.0)),
        "neutral": float(neutral_score)
    }
    dominant = max(scores, key=scores.get)
    ssum = sum(scores.values()) or 1.0
    confidence = scores[dominant] / ssum

    return dominant, float(confidence)



def analyze_video(path: str, frame_sample_interval: int = 3) -> dict[str, Any]:
    """
    Run MediaPipe Face Mesh on sampled frames; aggregate eye contact and emotion-style breakdown.

    Parameters
    ----------
    path : str
        Path to video file (readable by OpenCV).
    frame_sample_interval : int
        Process every Nth frame to bound CPU use on long recordings.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return _empty_result("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    focal = width
    center = (width / 2.0, height / 2.0)

    detector = get_face_landmarker()

    counts = {"confident": 0, "nervous": 0, "neutral": 0}
    frames_with_face = 0
    frames_eye_contact = 0
    yaw_sum = 0.0
    confidence_sum = 0.0
    stability_deltas: list[float] = []
    prev_nose: np.ndarray | None = None
    nose_positions: list[np.ndarray] = []
    idx = 0
    processed = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_sample_interval != 0:
            idx += 1
            continue
        idx += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_image)
        processed += 1

        if not res.face_landmarks:
            continue

        face_landmarks = res.face_landmarks[0]
        frames_with_face += 1

        pts = np.array(
            [
                _landmark_point(face_landmarks, _MESH_IDX["nose_tip"], w, h),
                _landmark_point(face_landmarks, _MESH_IDX["chin"], w, h),
                _landmark_point(face_landmarks, _MESH_IDX["left_eye_outer"], w, h),
                _landmark_point(face_landmarks, _MESH_IDX["right_eye_outer"], w, h),
                _landmark_point(face_landmarks, _MESH_IDX["mouth_left"], w, h),
                _landmark_point(face_landmarks, _MESH_IDX["mouth_right"], w, h),
            ],
            dtype=np.float64,
        )
        yaw, pitch = _head_pose_yaw_pitch(pts, focal, center)
        yaw_sum += yaw

        if abs(yaw) < 18.0 and abs(pitch) < 18.0:
            frames_eye_contact += 1

        smile = _mouth_smile_ratio(face_landmarks, w, h)
        brow = _brow_tension(face_landmarks, w, h)
        mar = _mar(face_landmarks, w, h)
        nose = _landmark_point(face_landmarks, _MESH_IDX["nose_tip"], w, h)
        if prev_nose is not None:
            stability_deltas.append(float(np.linalg.norm(nose - prev_nose)))
        prev_nose = nose
        nose_positions.append(nose)

        # Rolling jitter: std of last up to 5 nose positions
        window = nose_positions[-5:]
        arr = np.stack(window)
        jitter = float(np.std(arr, axis=0).mean()) if len(window) >= 2 else 0.0

        label, confidence = _classify_frame(FrameFeatures(yaw, pitch, smile, brow, mar, nose), jitter)
        counts[label] += 1
        confidence_sum += confidence

    cap.release()
    detector.close()

    if processed == 0:
        return _empty_result("No frames decoded")

    face_rate = frames_with_face / processed
    eye_rate = frames_eye_contact / frames_with_face if frames_with_face else 0.0
    total_c = sum(counts.values()) or 1
    breakdown = {k: counts[k] / total_c for k in counts}
    dominant = max(counts, key=counts.get)
    avg_confidence = confidence_sum / frames_with_face if frames_with_face else 0.0

    stability_score = 100.0
    if stability_deltas:
        mean_delta = float(np.mean(stability_deltas))
        stability_score = float(np.clip(100.0 - mean_delta * 15.0, 0.0, 100.0))

    return {
        "frames_analyzed": processed,
        "face_detection_rate": face_rate,
        "eye_contact_rate": eye_rate,
        "avg_head_yaw_deg": yaw_sum / frames_with_face if frames_with_face else 0.0,
        "emotion_breakdown": {**breakdown, "dominant": dominant, "confidence": float(round(avg_confidence, 4))},
        "landmark_stability_score": stability_score,
        "video_fps": fps,
    }



def _empty_result(reason: str) -> dict[str, Any]:
    return {
        "frames_analyzed": 0,
        "face_detection_rate": 0.0,
        "eye_contact_rate": 0.0,
        "avg_head_yaw_deg": 0.0,
        "emotion_breakdown": {"confident": 0.0, "nervous": 0.0, "neutral": 1.0, "dominant": "neutral"},
        "landmark_stability_score": 0.0,
        "video_fps": 0.0,
        "warning": reason,
    }
