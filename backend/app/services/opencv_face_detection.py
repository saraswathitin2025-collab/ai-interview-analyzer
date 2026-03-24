"""
OpenCV frontal face detection (Haar cascade) over sampled video frames.

Complements MediaPipe landmarks: this module answers \"was a face present in the 2D image\"
using the classic OpenCV detector.
"""

from __future__ import annotations

from typing import Any

import cv2


def analyze_opencv_face_detection(video_path: str, frame_sample_interval: int = 3) -> dict[str, Any]:
    """
    Run ``detectMultiScale`` on grayscale frames (sampled).

    Returns
    -------
    dict
        frames_analyzed, face_detection_rate, avg_faces_per_frame, opencv_backend
    """
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    classifier = cv2.CascadeClassifier(cascade_path)
    if classifier.empty():
        return {
            "frames_analyzed": 0,
            "face_detection_rate": 0.0,
            "avg_faces_per_frame": 0.0,
            "opencv_backend": "haar",
            "warning": "Haar cascade failed to load",
        }

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {
            "frames_analyzed": 0,
            "face_detection_rate": 0.0,
            "avg_faces_per_frame": 0.0,
            "opencv_backend": "haar",
            "warning": "Could not open video",
        }

    idx = 0
    processed = 0
    frames_with_face = 0
    face_count_total = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % frame_sample_interval != 0:
            idx += 1
            continue
        idx += 1
        processed += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48))
        n = len(faces)
        face_count_total += n
        if n > 0:
            frames_with_face += 1

    cap.release()

    if processed == 0:
        return {
            "frames_analyzed": 0,
            "face_detection_rate": 0.0,
            "avg_faces_per_frame": 0.0,
            "opencv_backend": "haar",
            "warning": "No frames decoded",
        }

    return {
        "frames_analyzed": processed,
        "face_detection_rate": frames_with_face / processed,
        "avg_faces_per_frame": face_count_total / processed,
        "opencv_backend": "haar",
    }
