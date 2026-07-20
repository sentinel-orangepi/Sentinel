"""
Clothing and face analysis using OpenCV only.
No model download, no training required.
Analyses crops of the person bounding box.
"""

from __future__ import annotations
import cv2
import numpy as np


class ClothingAnalyser:

    def __init__(self):
        # Haar cascade ships with OpenCV — no download needed
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def analyse(
        self,
        frame,
        person_box,         # BoundingBox with normalised coords
        frame_w: int,
        frame_h: int,
    ) -> dict:
        """
        Returns dict with boolean keys:
            face_occluded   → C1 signal
            all_dark        → C3 signal
            heavy_clothing  → C2 signal
        """
        x1 = int(person_box.x1 * frame_w)
        y1 = int(person_box.y1 * frame_h)
        x2 = int(person_box.x2 * frame_w)
        y2 = int(person_box.y2 * frame_h)

        # Guard: clamp to frame bounds
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame_w, x2), min(frame_h, y2)

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return {"face_occluded": False, "all_dark": False, "heavy_clothing": False}

        ph = crop.shape[0]

        # Face region: top 30% of person box
        face_region  = crop[:max(1, ph * 30 // 100), :]
        # Torso region: middle 50%
        torso_region = crop[ph * 25 // 100 : ph * 75 // 100, :]

        return {
            "face_occluded":   self._is_face_occluded(face_region),
            "all_dark":        self._is_all_dark(torso_region),
            "heavy_clothing":  self._is_heavy_clothing(crop),
        }

    def _is_face_occluded(self, region) -> bool:
        """
        No face detected in the upper 30% of person box = likely occluded.
        Uses Haar frontal face — fast, no GPU needed.
        """
        if region.size == 0 or region.shape[0] < 10 or region.shape[1] < 10:
            return False
        gray  = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(
            gray,
            scaleFactor  = 1.1,
            minNeighbors = 4,
            minSize      = (20, 20),
        )
        # No face found in face region = occluded
        return len(faces) == 0

    def _is_all_dark(self, region) -> bool:
        """
        HSV Value channel mean < 55 across torso = dark clothing.
        Threshold tuned for typical indoor/outdoor lighting.
        """
        if region.size == 0:
            return False
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        return float(hsv[:, :, 2].mean()) < 55

    def _is_heavy_clothing(self, crop) -> bool:
        """
        Bounding box width/height ratio > 0.52 = unusually wide silhouette.
        Proxy for layered/padded/concealment clothing.
        """
        if crop.size == 0:
            return False
        h, w = crop.shape[:2]
        return (w / max(h, 1)) > 0.52


# Module-level singleton — import this directly in main.py
analyser = ClothingAnalyser()