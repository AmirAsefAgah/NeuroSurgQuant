"""Masked image-space motion compensation using optical flow and a RANSAC similarity fit."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class MotionEstimate:
    dx: float
    dy: float
    dtheta_rad: float
    dscale: float
    n_inliers: int
    is_scope_repositioning: bool
    is_valid: bool = True


class MicroscopeMotionCompensator:
    """Track background landmarks and start a new coordinate segment after rejected fits."""

    def __init__(
        self,
        max_corners: int = 200,
        quality_level: float = 0.01,
        min_distance: int = 12,
        ransac_reproj_thresh: float = 3.0,
        scope_shift_px_thresh: float = 3.5,
        scale_jump_thresh: float = 0.035,
    ) -> None:
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.ransac_reproj_thresh = ransac_reproj_thresh
        self.scope_shift_px_thresh = scope_shift_px_thresh
        self.scale_jump_thresh = scale_jump_thresh
        self.prev_gray: np.ndarray | None = None
        self.prev_bg_mask: np.ndarray | None = None
        self.cum_affine = np.eye(3, dtype=np.float64)

    def step(
        self,
        frame_bgr: np.ndarray,
        fov_mask: np.ndarray,
        tool_mask: np.ndarray | None = None,
        glare_mask: np.ndarray | None = None,
    ) -> tuple[MotionEstimate, np.ndarray]:
        """Map the current image into the current motion segment's reference image."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        bg_mask = cv2.erode(fov_mask, np.ones((5, 5), dtype=np.uint8))
        if tool_mask is not None:
            dilated_tools = cv2.dilate(
                tool_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            )
            bg_mask[dilated_tools > 0] = 0
        if glare_mask is not None:
            bg_mask[glare_mask > 0] = 0

        prev_gray, prev_mask = self.prev_gray, self.prev_bg_mask
        self.prev_gray, self.prev_bg_mask = gray, bg_mask
        if prev_gray is None:
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, 0, False), self.cum_affine.copy()

        transform, n_inliers = self._fit_similarity(prev_gray, gray, prev_mask, bg_mask)
        if transform is None:
            self.cum_affine = np.eye(3, dtype=np.float64)
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, n_inliers, False, False), self.cum_affine.copy()

        center = np.array([gray.shape[1] / 2, gray.shape[0] / 2])
        dx, dy = transform[:, :2] @ center + transform[:, 2] - center
        scale = float(np.hypot(transform[0, 0], transform[1, 0]))
        theta = float(np.arctan2(transform[1, 0], transform[0, 0]))
        shift = float(np.hypot(dx, dy))
        scale_jump = scale <= 0 or abs(np.log(scale)) >= self.scale_jump_thresh
        valid = not scale_jump and shift <= min(gray.shape) / 4
        if valid:
            self.cum_affine = self.cum_affine @ np.vstack(
                [cv2.invertAffineTransform(transform), [0.0, 0.0, 1.0]]
            )
        else:
            self.cum_affine = np.eye(3, dtype=np.float64)
        return MotionEstimate(
            float(dx), float(dy), theta, scale, n_inliers,
            scale_jump or shift >= self.scope_shift_px_thresh, valid,
        ), self.cum_affine.copy()

    def _fit_similarity(
        self,
        prev_gray: np.ndarray,
        gray: np.ndarray,
        prev_mask: np.ndarray,
        bg_mask: np.ndarray,
    ) -> tuple[np.ndarray | None, int]:
        prev = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=self.max_corners, qualityLevel=self.quality_level,
            minDistance=self.min_distance, mask=prev_mask,
        )
        if prev is None or len(prev) < 6:
            return None, 0
        flow_options = {"winSize": (21, 21), "maxLevel": 3}
        curr, forward, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, prev, None, **flow_options)
        if curr is None or forward is None:
            return None, 0
        prev, curr = prev[forward.ravel() == 1], curr[forward.ravel() == 1]
        height, width = gray.shape
        xy = curr.reshape(-1, 2)
        inside = ((xy >= 0) & (xy < (width - 1, height - 1))).all(axis=1)
        prev, curr = prev[inside], curr[inside]
        if len(curr) < 6:
            return None, 0
        x, y = np.rint(curr.reshape(-1, 2)).astype(int).T
        background = bg_mask[y, x] > 0
        prev, curr = prev[background], curr[background]
        if len(curr) < 6:
            return None, 0
        back, backward, _ = cv2.calcOpticalFlowPyrLK(gray, prev_gray, curr, None, **flow_options)
        if back is None or backward is None:
            return None, 0
        consistent = (backward.ravel() == 1) & (np.linalg.norm((back - prev).reshape(-1, 2), axis=1) < 2)
        prev, curr = prev[consistent].reshape(-1, 2), curr[consistent].reshape(-1, 2)
        if len(prev) < 6:
            return None, 0

        transform, inliers = cv2.estimateAffinePartial2D(
            prev, curr, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_reproj_thresh
        )
        if transform is None or inliers is None or not np.isfinite(transform).all():
            return None, 0
        support = prev[inliers.ravel() == 1]
        n_inliers = len(support)
        if n_inliers < max(6, len(prev) / 2) or np.any(np.ptp(support, axis=0) < self.min_distance):
            return None, n_inliers
        return transform, n_inliers


def compensate_point(pt_xy: tuple[float, float], cum_affine: np.ndarray) -> tuple[float, float]:
    """Project a pixel coordinate into the current motion segment's reference image."""
    mapped = cum_affine @ np.array([pt_xy[0], pt_xy[1], 1.0])
    return float(mapped[0]), float(mapped[1])
