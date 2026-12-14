"""Instrument masks, approximate skeleton tip localization and temporal association."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class ToolDetection:
    track_id: int
    label: str
    tip_x: float
    tip_y: float
    centroid_x: float
    centroid_y: float
    area_px: float
    orientation_rad: float = 0.0
    shaft_width_px: float = 30.0
    confidence: float = 1.0
    bbox_xyxy: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)


class BaseInstrumentTracker:
    """Shared detector and tracking interface."""

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        fov_mask: np.ndarray,
        glare_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        raise NotImplementedError


# Skeleton tip localization

def _morphological_skeleton(binary_mask: np.ndarray, max_iters: int = 80) -> np.ndarray:
    """Compute a morphological skeleton."""
    img = (binary_mask > 0).astype(np.uint8) * 255
    skel = np.zeros_like(img)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    for _ in range(max_iters):
        eroded = cv2.erode(img, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(img, opened)
        skel = cv2.bitwise_or(skel, temp)
        img = eroded
        if cv2.countNonZero(img) == 0:
            break
    return skel


def localize_tip_skeleton_and_obb(
    inst_mask: np.ndarray,
    fov_mask: np.ndarray,
) -> Tuple[Tuple[float, float], Tuple[float, float], float, float, Tuple[float, float, float, float]]:
    """Localize instrument distal tip, centroid, orientation, and shaft width via skeleton + OBB."""
    ys, xs = np.where(inst_mask > 0)
    if len(xs) < 5:
        return (0.0, 0.0), (0.0, 0.0), 0.0, 30.0, (0.0, 0.0, 0.0, 0.0)

    x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
    cx, cy = float(xs.mean()), float(ys.mean())

    # Crop to bounding box with padding for fast skeleton + distance transform
    pad = 4
    h_img, w_img = inst_mask.shape[:2]
    rx1, ry1 = max(int(x1) - pad, 0), max(int(y1) - pad, 0)
    rx2, ry2 = min(int(x2) + pad + 1, w_img), min(int(y2) + pad + 1, h_img)
    crop = (inst_mask[ry1:ry2, rx1:rx2] > 0).astype(np.uint8) * 255

    # Rotated bounding box.
    cnts, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cnt = max(cnts, key=cv2.contourArea)
        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), angle_deg = rect
        if rw < rh:
            major_len, minor_len = rh, rw
            angle_rad = np.deg2rad(angle_deg + 90.0)
        else:
            major_len, minor_len = rw, rh
            angle_rad = np.deg2rad(angle_deg)
    else:
        major_len, minor_len = max(x2 - x1, y2 - y1), min(x2 - x1, y2 - y1)
        angle_rad = 0.0

    # Distance transform for robust shaft width estimation
    dist_inst = cv2.distanceTransform(crop, cv2.DIST_L2, 5)
    skel = _morphological_skeleton(crop)
    sy, sx = np.where(skel > 0)

    if len(sx) >= 3:
        radii = dist_inst[sy, sx]
        shaft_width_px = float(2.0 * np.median(radii[radii > 0])) if np.any(radii > 0) else float(minor_len)
        skel_pts_global = np.column_stack([sx + rx1, sy + ry1]).astype(np.float64)
    else:
        shaft_width_px = float(max(minor_len, 4.0))
        skel_pts_global = np.column_stack([xs, ys]).astype(np.float64)

    shaft_width_px = float(np.clip(shaft_width_px, 4.0, max(minor_len * 1.5, 80.0)))

    # Use distance from the FOV boundary as a heuristic for the distal tip.
    fov_dist = cv2.distanceTransform((fov_mask > 0).astype(np.uint8), cv2.DIST_L2, 5)

    # Project skeleton points onto the OBB major axis to find the two extreme ends
    axis_vec = np.array([np.cos(angle_rad), np.sin(angle_rad)], dtype=np.float64)
    centered = skel_pts_global - np.array([cx, cy])
    proj = centered @ axis_vec
    p_lo = skel_pts_global[int(np.argmin(proj))]
    p_hi = skel_pts_global[int(np.argmax(proj))]

    # Pick the endpoint that is deeper inside the FOV (farther from the circular vignette entry border)
    d_lo = float(fov_dist[int(np.clip(p_lo[1], 0, h_img - 1)), int(np.clip(p_lo[0], 0, w_img - 1))])
    d_hi = float(fov_dist[int(np.clip(p_hi[1], 0, h_img - 1)), int(np.clip(p_hi[0], 0, w_img - 1))])
    if d_hi >= d_lo:
        tip_pt = p_hi
        base_pt = p_lo
    else:
        tip_pt = p_lo
        base_pt = p_hi

    # Orient angle_rad consistently from base -> tip
    dir_vec = tip_pt - base_pt
    if np.hypot(dir_vec[0], dir_vec[1]) > 1e-3:
        angle_rad = float(np.arctan2(dir_vec[1], dir_vec[0]))

    return (
        (float(tip_pt[0]), float(tip_pt[1])),
        (cx, cy),
        float(angle_rad),
        shaft_width_px,
        (x1, y1, x2, y2),
    )


# Temporal association

def _bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


@dataclass
class _KalmanTrack:
    track_id: int
    state: np.ndarray  # [tip_x, tip_y, vx, vy]
    P: np.ndarray
    last_bbox: Tuple[float, float, float, float]
    time_since_update: int = 0
    score_history: List[float] = field(default_factory=list)

    def predict(self, dt: float = 1.0) -> None:
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.92, 0.0],
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=np.float64,
        )
        Q = np.diag([4.0, 4.0, 16.0, 16.0])
        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q
        self.time_since_update += 1

    def update(self, det: ToolDetection) -> ToolDetection:
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.diag([9.0, 9.0])
        z = np.array([det.tip_x, det.tip_y], dtype=np.float64)
        y = z - H @ self.state
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.state = self.state + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P

        self.time_since_update = 0
        self.last_bbox = det.bbox_xyxy
        self.score_history.append(det.confidence)
        if len(self.score_history) > 15:
            self.score_history.pop(0)

        # Smooth confidence over recent detections.
        mean_confidence = float(np.mean(self.score_history[-5:]))
        smoothed_tip_x = float(self.state[0])
        smoothed_tip_y = float(self.state[1])

        return ToolDetection(
            track_id=self.track_id,
            label=det.label,
            tip_x=smoothed_tip_x,
            tip_y=smoothed_tip_y,
            centroid_x=det.centroid_x,
            centroid_y=det.centroid_y,
            area_px=det.area_px,
            orientation_rad=det.orientation_rad,
            shaft_width_px=det.shaft_width_px,
            confidence=mean_confidence,
            bbox_xyxy=det.bbox_xyxy,
        )


class TemporalTipAssociator:
    """Associate detections in two confidence bands using position and box overlap."""

    def __init__(
        self,
        high_conf_thresh: float = 0.45,
        low_conf_thresh: float = 0.15,
        max_tip_dist_px: float = 110.0,
        max_lost_frames: int = 20,
        iou_weight: float = 0.45,
    ) -> None:
        self.high_conf_thresh = high_conf_thresh
        self.low_conf_thresh = low_conf_thresh
        self.max_tip_dist_px = max_tip_dist_px
        self.max_lost_frames = max_lost_frames
        self.iou_weight = iou_weight
        self.tracks: List[_KalmanTrack] = []
        self._next_id: int = 0

    def _cost_matrix(self, tracks: List[_KalmanTrack], dets: List[ToolDetection]) -> np.ndarray:
        cost = np.full((len(tracks), len(dets)), 1e6, dtype=np.float64)
        for i, tr in enumerate(tracks):
            px, py = float(tr.state[0]), float(tr.state[1])
            for j, det in enumerate(dets):
                dist = float(np.hypot(det.tip_x - px, det.tip_y - py))
                iou = _bbox_iou(tr.last_bbox, det.bbox_xyxy)
                if dist <= self.max_tip_dist_px or iou >= 0.15:
                    norm_dist = min(dist / max(self.max_tip_dist_px, 1.0), 1.5)
                    cost[i, j] = (1.0 - self.iou_weight) * norm_dist + self.iou_weight * (1.0 - iou)
        return cost

    def _match(
        self, tracks: List[_KalmanTrack], dets: List[ToolDetection], max_cost: float = 0.95
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or not dets:
            return [], list(range(len(tracks))), list(range(len(dets)))
        C = self._cost_matrix(tracks, dets)
        row_ind, col_ind = linear_sum_assignment(C)
        matches, unmatched_t, unmatched_d = [], [], []
        matched_t, matched_d = set(), set()
        for r, c in zip(row_ind, col_ind):
            if C[r, c] <= max_cost:
                matches.append((r, c))
                matched_t.add(r)
                matched_d.add(c)
        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matches, unmatched_t, unmatched_d

    def update(self, detections: List[ToolDetection]) -> List[ToolDetection]:
        for tr in self.tracks:
            tr.predict()

        high_dets = [d for d in detections if d.confidence >= self.high_conf_thresh]
        low_dets = [
            d for d in detections if self.low_conf_thresh <= d.confidence < self.high_conf_thresh
        ]

        # Match high-confidence detections first.
        matches1, unm_t1, unm_d1 = self._match(self.tracks, high_dets)
        active_outputs: List[ToolDetection] = []
        for ti, di in matches1:
            active_outputs.append(self.tracks[ti].update(high_dets[di]))

        # Allow low-confidence detections to extend existing tracks.
        rem_tracks = [self.tracks[i] for i in unm_t1]
        matches2, _, _ = self._match(rem_tracks, low_dets, max_cost=0.85)
        for rti, di in matches2:
            active_outputs.append(rem_tracks[rti].update(low_dets[di]))

        # Spawn new tracks for unmatched high-confidence detections
        for di in unm_d1:
            d = high_dets[di]
            tr = _KalmanTrack(
                track_id=self._next_id,
                state=np.array([d.tip_x, d.tip_y, 0.0, 0.0], dtype=np.float64),
                P=np.diag([25.0, 25.0, 100.0, 100.0]),
                last_bbox=d.bbox_xyxy,
                score_history=[d.confidence],
            )
            self._next_id += 1
            self.tracks.append(tr)
            active_outputs.append(
                ToolDetection(
                    track_id=tr.track_id,
                    label=d.label,
                    tip_x=d.tip_x,
                    tip_y=d.tip_y,
                    centroid_x=d.centroid_x,
                    centroid_y=d.centroid_y,
                    area_px=d.area_px,
                    orientation_rad=d.orientation_rad,
                    shaft_width_px=d.shaft_width_px,
                    confidence=d.confidence,
                    bbox_xyxy=d.bbox_xyxy,
                )
            )

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost_frames]
        return active_outputs


class YOLOSegTracker(BaseInstrumentTracker):
    """Track instrument tips from the masks of a compatible YOLO segmentation model."""

    def __init__(
        self,
        weights_path: str,
        conf_thresh: float = 0.20,
        max_tools: int = 4,
        associate_tracks: bool = True,
        min_area_px: int = 180,
        min_shaft_width_px: float = 15.0,
    ) -> None:
        if not Path(weights_path).is_file():
            raise FileNotFoundError(f"YOLO weights do not exist: {weights_path}")
        try:
            from ultralytics import YOLO  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "YOLOSegTracker requires `ultralytics` (`pip install ultralytics`)."
            ) from exc
        self.model = YOLO(weights_path)
        self.conf_thresh = conf_thresh
        self.max_tools = max_tools
        self.associate_tracks = associate_tracks
        self.min_area_px = min_area_px
        self.min_shaft_width_px = min_shaft_width_px
        self.associator = TemporalTipAssociator()

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        fov_mask: np.ndarray,
        glare_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        h, w = frame_bgr.shape[:2]
        mask_out = np.zeros((h, w), dtype=np.uint8)
        masked_bgr = cv2.bitwise_and(frame_bgr, frame_bgr, mask=fov_mask)
        results = self.model.predict(masked_bgr, conf=self.conf_thresh, verbose=False)
        if not results or results[0].masks is None:
            return self.associator.update([]), mask_out

        res = results[0]
        raw_dets: List[ToolDetection] = []
        for i, poly in enumerate(res.masks.xy):
            if len(poly) < 3:
                continue
            pts = np.round(poly).astype(np.int32)
            inst_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(inst_mask, [pts], 255)
            inst_mask = cv2.bitwise_and(inst_mask, fov_mask)
            area = float(np.count_nonzero(inst_mask))
            if area < float(self.min_area_px):
                continue

            tip_xy, cent_xy, orient_rad, shaft_w, bbox = localize_tip_skeleton_and_obb(
                inst_mask, fov_mask
            )
            if shaft_w < self.min_shaft_width_px:
                continue
            mask_out = cv2.bitwise_or(mask_out, inst_mask)
            cls_idx = int(res.boxes.cls[i].item())
            cls_name = str(res.names.get(cls_idx, f"tool_{cls_idx}"))
            conf = float(res.boxes.conf[i].item())
            raw_dets.append(
                ToolDetection(
                    track_id=i,
                    label=cls_name,
                    tip_x=tip_xy[0],
                    tip_y=tip_xy[1],
                    centroid_x=cent_xy[0],
                    centroid_y=cent_xy[1],
                    area_px=area,
                    orientation_rad=orient_rad,
                    shaft_width_px=shaft_w,
                    confidence=conf,
                    bbox_xyxy=bbox,
                )
            )

        raw_dets = sorted(raw_dets, key=lambda d: d.confidence * d.area_px, reverse=True)[: self.max_tools]
        tracked = self.associator.update(raw_dets) if self.associate_tracks else raw_dets
        return tracked, mask_out


# Backward-compatible alias
YOLOSegTrackerStub = YOLOSegTracker


class ColorContourTipTracker(BaseInstrumentTracker):
    """CPU fallback using glare-masked contour segmentation and tip localization."""

    def __init__(self, min_area_px: int = 180, max_tools: int = 2) -> None:
        self.min_area_px = min_area_px
        self.max_tools = max_tools
        self.associator = TemporalTipAssociator()

    def detect_and_track(
        self,
        frame_bgr: np.ndarray,
        fov_mask: np.ndarray,
        glare_mask: Optional[np.ndarray] = None,
    ) -> Tuple[List[ToolDetection], np.ndarray]:
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        metallic = (hsv[:, :, 1] < 65) & (hsv[:, :, 2] > 95) & (hsv[:, :, 2] < 245)
        tool_mask = (metallic.astype(np.uint8) * 255) & fov_mask
        if glare_mask is not None:
            tool_mask = cv2.bitwise_and(tool_mask, cv2.bitwise_not(glare_mask))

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
        clean_mask = np.zeros_like(tool_mask)
        raw_dets: List[ToolDetection] = []
        for idx, cnt in enumerate(contours):
            inst_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.drawContours(inst_mask, [cnt], -1, 255, thickness=-1)
            clean_mask = cv2.bitwise_or(clean_mask, inst_mask)
            tip_xy, cent_xy, orient_rad, shaft_w, bbox = localize_tip_skeleton_and_obb(
                inst_mask, fov_mask
            )
            raw_dets.append(
                ToolDetection(
                    track_id=idx,
                    label="surgical_instrument",
                    tip_x=tip_xy[0],
                    tip_y=tip_xy[1],
                    centroid_x=cent_xy[0],
                    centroid_y=cent_xy[1],
                    area_px=float(cv2.contourArea(cnt)),
                    orientation_rad=orient_rad,
                    shaft_width_px=shaft_w,
                    confidence=0.85,
                    bbox_xyxy=bbox,
                )
            )

        tracked = self.associator.update(raw_dets)
        return tracked, clean_mask


def create_instrument_tracker(cfg: dict) -> BaseInstrumentTracker:
    """Factory that instantiates YOLOSegTracker when trained weights exist, else upgraded fallback."""
    t_cfg = cfg.get("tracking", {})
    weights = t_cfg.get("yolo_weights_path")
    if weights:
        return YOLOSegTracker(
            weights_path=weights,
            conf_thresh=float(t_cfg.get("yolo_conf_thresh", 0.20)),
            max_tools=int(t_cfg.get("max_tools", 2)),
            min_area_px=int(t_cfg.get("min_tool_area_px", 180)),
            min_shaft_width_px=float(t_cfg.get("min_shaft_width_px", 15.0)),
        )
    return ColorContourTipTracker(
        min_area_px=int(t_cfg.get("min_tool_area_px", 180)),
        max_tools=int(t_cfg.get("max_tools", 2)),
    )
