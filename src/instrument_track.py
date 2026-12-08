"""Modular instrument segmentation and distal tip tracking."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import cv2
import numpy as np


@dataclass
class ToolDetection:
    track_id: int
    label: str
    tip_x: float
    tip_y: float
    centroid_x: float
    centroid_y: float
    area_px: float


class BaseInstrumentTracker:
    """Abstract interface so classical OpenCV and YOLOv11-seg/ByteTrack share one API."""

    def detect_and_track(
        self, frame_bgr: np.ndarray, fov_mask: np.ndarray
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        raise NotImplementedError


class ColorContourTipTracker(BaseInstrumentTracker):
    """
    Zero-dependency baseline tracker for metallic/low-saturation microsurgical shafts
    against warm parenchymal backgrounds. Extracts the distal tip farthest from the FOV entry.
    """

    def __init__(self, min_area_px: int = 180, max_tools: int = 2) -> None:
        self.min_area_px = min_area_px
        self.max_tools = max_tools
        self.prev_tips: Dict[int, Tuple[float, float]] = {}

    def detect_and_track(
        self, frame_bgr: np.ndarray, fov_mask: np.ndarray
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        # Metallic instruments exhibit low saturation and moderate-to-high brightness
        metallic = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 95) & (hsv[:, :, 2] < 245)
        tool_mask = (metallic.astype(np.uint8) * 255) & fov_mask

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tool_mask = cv2.morphologyEx(tool_mask, cv2.MORPH_OPEN, kernel)
        tool_mask = cv2.morphologyEx(tool_mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(tool_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(
            [c for c in contours if cv2.contourArea(c) >= self.min_area_px],
            key=cv2.contourArea,
            reverse=True,
        )[: self.max_tools]

        h, w = frame_bgr.shape[:2]
        center = np.array([w / 2.0, h / 2.0])

        detections: List[ToolDetection] = []
        clean_mask = np.zeros_like(tool_mask)
        for idx, cnt in enumerate(contours):
            cv2.drawContours(clean_mask, [cnt], -1, 255, thickness=-1)
            pts = cnt.reshape(-1, 2).astype(np.float64)
            # Distal surgical tip is typically the contour point closest to the FOV center
            dists_to_center = np.linalg.norm(pts - center, axis=1)
            tip = pts[int(np.argmin(dists_to_center))]
            M = cv2.moments(cnt)
            cx = M["m10"] / max(M["m00"], 1e-6)
            cy = M["m01"] / max(M["m00"], 1e-6)
            track_id = 0 if tip[0] < w / 2.0 else 1  # Left vs Right hand proxy
            label = "left_instrument" if track_id == 0 else "right_instrument"
            detections.append(
                ToolDetection(
                    track_id=track_id,
                    label=label,
                    tip_x=float(tip[0]),
                    tip_y=float(tip[1]),
                    centroid_x=float(cx),
                    centroid_y=float(cy),
                    area_px=float(cv2.contourArea(cnt)),
                )
            )
        return detections, clean_mask


class YOLOSegTrackerStub(BaseInstrumentTracker):
    """
    Phase 2 placeholder for Ultralytics YOLOv11-seg + ByteTrack fine-tuned on NeuroSurgicalTools.
    Install `ultralytics>=8.3.0` and supply trained `.pt` weights to activate.
    """

    def __init__(self, weights_path: str) -> None:
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "YOLOSegTrackerStub requires `ultralytics`. Install Phase 2 dependencies first."
            ) from exc
        self.model = YOLO(weights_path)

    def detect_and_track(
        self, frame_bgr: np.ndarray, fov_mask: np.ndarray
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        results = self.model.track(frame_bgr, persist=True, tracker="bytetrack.yaml", verbose=False)
        h, w = frame_bgr.shape[:2]
        mask_out = np.zeros((h, w), dtype=np.uint8)
        dets: List[ToolDetection] = []
        if not results or results[0].masks is None:
            return dets, mask_out

        res = results[0]
        for i, poly in enumerate(res.masks.xy):
            if len(poly) < 3:
                continue
            pts = poly.astype(np.int32)
            cv2.fillPoly(mask_out, [pts], 255)
            center = np.array([w / 2.0, h / 2.0])
            tip = poly[int(np.argmin(np.linalg.norm(poly - center, axis=1)))]
            tid = int(res.boxes.id[i].item()) if res.boxes.id is not None else i
            cls_name = res.names[int(res.boxes.cls[i].item())]
            dets.append(
                ToolDetection(
                    track_id=tid,
                    label=cls_name,
                    tip_x=float(tip[0]),
                    tip_y=float(tip[1]),
                    centroid_x=float(poly[:, 0].mean()),
                    centroid_y=float(poly[:, 1].mean()),
                    area_px=float(cv2.contourArea(pts)),
                )
            )
        return dets, mask_out
