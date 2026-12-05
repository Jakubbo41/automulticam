"""Who is singing: face detection (YuNet, OpenCV) + mouth movement between frames.

For the biggest face in each analysed frame we cut out the mouth area and compare it
with the same area in the previous frame (0.25 s earlier). A singing mouth keeps
changing; a closed or still mouth does not. Movement of the whole head is subtracted
using the eye area, so a moving camera or a nodding head does not count as singing.

Works on close-ups and medium shots. In wide shots faces are too small and the score is 0.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import vision

URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
       "face_detection_yunet_2023mar.onnx")
FACE_METRICS = ("face_size", "mouth_act")


def model_path() -> Path:
    p = vision.MODEL_DIR.parent / "face_detection_yunet_2023mar.onnx"
    if not p.exists() or p.stat().st_size < 10_000:
        p.parent.mkdir(parents=True, exist_ok=True)
        print("  pobieram detektor twarzy (jednorazowo, 0,2 MB)...")
        tmp = p.with_suffix(".part")
        with urllib.request.urlopen(URL) as r, open(tmp, "wb") as fh:
            fh.write(r.read())
        tmp.replace(p)
    return p


class FaceTracker:
    """Per-camera state: keeps the previous mouth/eye patches."""

    def __init__(self, w: int, h: int, detector=None):
        if detector is None:
            detector = cv2.FaceDetectorYN.create(str(model_path()), "", (w, h), 0.6, 0.3, 20)
        self.det = detector
        self.det.setInputSize((w, h))
        self.w, self.h = w, h
        self.prev = None  # (mouth patch, eye patch, face centre)

    @staticmethod
    def _patch(gray, x0, y0, x1, y1, size):
        h, w = gray.shape
        x0, x1 = int(max(0, x0)), int(min(w, x1))
        y0, y1 = int(max(0, y0)), int(min(h, y1))
        if x1 - x0 < 3 or y1 - y0 < 3:
            return None
        p = cv2.resize(gray[y0:y1, x0:x1], size, interpolation=cv2.INTER_AREA).astype(np.float32)
        return (p - p.mean()) / (p.std() + 8.0)  # robust to stage-light flicker

    def update(self, rgb: np.ndarray, gray: np.ndarray) -> tuple[float, float]:
        """Return (biggest face height / frame height, mouth activity) for this frame."""
        _, faces = self.det.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if faces is None or len(faces) == 0:
            self.prev = None
            return 0.0, 0.0
        f = max(faces, key=lambda r: r[2] * r[3])
        x, y, fw, fh = f[:4]
        reye, leye, nose = f[4:6], f[6:8], f[8:10]
        rm, lm = f[10:12], f[12:14]
        size = float(fh / self.h)
        mouth_w = max(abs(lm[0] - rm[0]), fw * 0.25)
        my = (rm[1] + lm[1]) / 2
        mouth = self._patch(gray, min(rm[0], lm[0]) - 0.3 * mouth_w, nose[1] + 0.3 * (my - nose[1]),
                            max(rm[0], lm[0]) + 0.3 * mouth_w, my + 0.9 * (my - nose[1]), (24, 16))
        eye_w = abs(leye[0] - reye[0])
        ey = (reye[1] + leye[1]) / 2
        eyes = self._patch(gray, min(reye[0], leye[0]) - 0.3 * eye_w, ey - 0.35 * eye_w,
                           max(reye[0], leye[0]) + 0.3 * eye_w, ey + 0.35 * eye_w, (24, 10))
        centre = np.array([x + fw / 2, y + fh / 2])
        act = 0.0
        if mouth is not None and eyes is not None and self.prev is not None:
            pm, pe, pc = self.prev
            same_face = np.linalg.norm(centre - pc) < 0.5 * fw
            if same_face:
                act = max(0.0, float(np.abs(mouth - pm).mean() - np.abs(eyes - pe).mean()))
        self.prev = (mouth, eyes, centre) if mouth is not None and eyes is not None else None
        return size, act


def singing_score(face: np.ndarray, step: float, thr: float = 0.25) -> np.ndarray:
    """face: (2, n) [face_size, mouth_act] -> 0..1 'someone is singing in this shot'.

    Mouth activity is averaged over ~1 s, scaled by threshold `thr` and weighted by
    face size (bigger face = more convincing close-up of the singer).
    """
    size, act = np.nan_to_num(face[0]), np.nan_to_num(face[1])
    k = max(1, int(round(1.0 / step)))
    act = np.convolve(act, np.ones(k) / k, mode="same")
    s = np.clip(act / thr, 0, 1) * np.clip(size / 0.15, 0, 1)
    s[~np.isfinite(face[0])] = np.nan
    return s
