"""
MediaPipe Face Mesh: facial landmarks, head pose (yaw/pitch), and eye-contact proxy.

No emotion classification here — only geometry / stability used for scoring and reports.
"""

from __future__ import annotations

from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from app.services.video_analysis import (
    _brow_tension,
    _head_pose_yaw_pitch,
    _landmark_point,
    _mar,
    _mouth_smile_ratio,
    _MESH_IDX,
    get_face_landmarker
)


def analyze_mediapipe_pose(video_path: str, frame_sample_interval: int = 3) -> dict[str, Any]:
    """
    Head pose + eye-contact rate + landmark stability (no FER / heuristic emotion buckets).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return _empty_pose("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    focal = float(width)
    center = (width / 2.0, height / 2.0)

    detector = get_face_landmarker()

    frames_with_face = 0
    frames_eye_contact = 0
    yaw_sum = 0.0
    pitch_sum = 0.0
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
        pitch_sum += pitch

        if abs(yaw) < 18.0 and abs(pitch) < 18.0:
            frames_eye_contact += 1

        nose = _landmark_point(face_landmarks, _MESH_IDX["nose_tip"], w, h)
        if prev_nose is not None:
            stability_deltas.append(float(np.linalg.norm(nose - prev_nose)))
        prev_nose = nose
        nose_positions.append(nose)

    cap.release()
    detector.close()

    if processed == 0:
        return _empty_pose("No frames decoded")

    face_rate = frames_with_face / processed
    eye_rate = frames_eye_contact / frames_with_face if frames_with_face else 0.0
    stability_score = 100.0
    if stability_deltas:
        mean_delta = float(np.mean(stability_deltas))
        stability_score = float(np.clip(100.0 - mean_delta * 15.0, 0.0, 100.0))

    return {
        "frames_analyzed": processed,
        "face_detection_rate": face_rate,
        "eye_contact_rate": eye_rate,
        "avg_head_yaw_deg": yaw_sum / frames_with_face if frames_with_face else 0.0,
        "avg_head_pitch_deg": pitch_sum / frames_with_face if frames_with_face else 0.0,
        "landmark_stability_score": stability_score,
        "video_fps": fps,
        "mediapipe": "face_mesh",
    }


def _empty_pose(reason: str) -> dict[str, Any]:
    return {
        "frames_analyzed": 0,
        "face_detection_rate": 0.0,
        "eye_contact_rate": 0.0,
        "avg_head_yaw_deg": 0.0,
        "avg_head_pitch_deg": 0.0,
        "landmark_stability_score": 0.0,
        "video_fps": 0.0,
        "mediapipe": "face_mesh",
        "warning": reason,
    }


def sample_frame_geometry_features(video_path: str, frame_sample_interval: int = 5) -> dict[str, float] | None:
    """Single-frame aggregated smile / brow / MAR for emotion fallback (cheap scan)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None

    detector = get_face_landmarker()

    smiles: list[float] = []
    brows: list[float] = []
    mars: list[float] = []
    idx = 0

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
        if not res.face_landmarks:
            continue
        lm = res.face_landmarks[0]
        smiles.append(_mouth_smile_ratio(lm, w, h))
        brows.append(_brow_tension(lm, w, h))
        mars.append(_mar(lm, w, h))

    cap.release()
    detector.close()

    if not smiles:
        return None

    return {
        "smile": float(np.mean(smiles)),
        "brow": float(np.mean(brows)),
        "mar": float(np.mean(mars)),
    }
