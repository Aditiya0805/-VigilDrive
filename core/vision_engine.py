"""Vision engine: CLAHE pre-processing, MediaPipe Face Mesh, EAR, MAR and head-pitch ratio."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial.distance import euclidean

# --- Landmark indices (MediaPipe Face Mesh) ---
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = [13, 14, 78, 308]  # top, bottom, left, right
INNER_LIP = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415,
             308, 324, 318, 402, 317, 14, 87, 178, 88, 95]  # contour for drawing only
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10


@dataclass
class FaceMetrics:
    face_found: bool = False
    ear: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    mar: float = 0.0
    pitch_ratio: float = 0.0
    left_eye_pts: Optional[np.ndarray] = None
    right_eye_pts: Optional[np.ndarray] = None
    mouth_pts: Optional[np.ndarray] = None


def eye_aspect_ratio(p: np.ndarray) -> float:
    """EAR = (|P2-P6| + |P3-P5|) / (2 * |P1-P4|), p is 6x2 in the order P1..P6."""
    vertical = euclidean(p[1], p[5]) + euclidean(p[2], p[4])
    horizontal = euclidean(p[0], p[3])
    return vertical / (2.0 * horizontal) if horizontal > 1e-6 else 0.0


def mouth_aspect_ratio(p: np.ndarray) -> float:
    """MAR = |top-bottom| / |left-right|, p order: top, bottom, left, right."""
    width = euclidean(p[2], p[3])
    return euclidean(p[0], p[1]) / width if width > 1e-6 else 0.0


def pitch_ratio(nose: np.ndarray, chin: np.ndarray, forehead: np.ndarray) -> float:
    """Vertical displacement ratio of the nose tip between forehead and chin.
    Roughly constant when facing the camera; shifts when the head nods."""
    span = chin[1] - forehead[1]
    return float((nose[1] - forehead[1]) / span) if abs(span) > 1e-6 else 0.0


class VisionEngine:
    def __init__(self):
        self._face_mesh = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def apply_clahe(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Night mode: CLAHE strictly on the L channel of LAB."""
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self._clahe.apply(l)
        return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

    def process(self, frame_bgr: np.ndarray, night_mode: bool = False
                ) -> Tuple[np.ndarray, FaceMetrics]:
        if night_mode:
            frame_bgr = self.apply_clahe(frame_bgr)
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._face_mesh.process(rgb)

        if not res.multi_face_landmarks:
            return frame_bgr, FaceMetrics(face_found=False)

        lm = res.multi_face_landmarks[0].landmark

        def pts(idx):  # pixel coordinates keep the true aspect ratio
            return np.array([[lm[i].x * w, lm[i].y * h] for i in idx], dtype=np.float64)

        left, right, mouth = pts(LEFT_EYE), pts(RIGHT_EYE), pts(MOUTH)
        l_ear, r_ear = eye_aspect_ratio(left), eye_aspect_ratio(right)
        nose, chin, fore = pts([NOSE_TIP])[0], pts([CHIN])[0], pts([FOREHEAD])[0]

        metrics = FaceMetrics(
            face_found=True,
            ear=(l_ear + r_ear) / 2.0,
            left_ear=l_ear,
            right_ear=r_ear,
            mar=mouth_aspect_ratio(mouth),
            pitch_ratio=pitch_ratio(nose, chin, fore),
            left_eye_pts=left.astype(np.int32),
            right_eye_pts=right.astype(np.int32),
            mouth_pts=pts(INNER_LIP).astype(np.int32),
        )
        return frame_bgr, metrics

    @staticmethod
    def draw_contours(frame: np.ndarray, m: FaceMetrics) -> None:
        """Subtle eye and mouth contour polylines."""
        if not m.face_found:
            return
        for poly in (m.left_eye_pts, m.right_eye_pts):
            cv2.polylines(frame, [poly], True, (255, 220, 120), 1, cv2.LINE_AA)
        cv2.polylines(frame, [m.mouth_pts], True, (180, 255, 180), 1, cv2.LINE_AA)

    def close(self) -> None:
        self._face_mesh.close()
