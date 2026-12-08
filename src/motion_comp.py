"""Microscope camera motion compensation using masked sparse optical flow + RANSAC."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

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


class MicroscopeMotionCompensator:
    """Tracks background cortical/tissue motion while masking out moving instruments."""

    def __init__(
        self,
        max_corners: int = 200,
        quality_level: float = 0.01,
        min_distance: int = 12,
        ransac_reproj_thresh: float = 3.0,
        scope_shift_px_thresh: float = 3.5,
    ) -> None:
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.ransac_reproj_thresh = ransac_reproj_thresh
        self.scope_shift_px_thresh = scope_shift_px_thresh
        self.prev_gray: np.ndarray | None = None
        self.cum_affine = np.eye(3, dtype=np.float64)

    def step(
        self,
        frame_bgr: np.ndarray,
        fov_mask: np.ndarray,
        tool_mask: np.ndarray | None = None,
    ) -> Tuple[MotionEstimate, np.ndarray]:
        """Estimate frame-to-frame camera transform and update cumulative world transform."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        bg_mask = fov_mask.copy()
        if tool_mask is not None:
            dilated_tools = cv2.dilate(
                tool_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            )
            bg_mask = cv2.bitwise_and(bg_mask, cv2.bitwise_not(dilated_tools))

        if self.prev_gray is None:
            self.prev_gray = gray
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, 0, False), self.cum_affine.copy()

        pts_prev = cv2.goodFeaturesToTrack(
            self.prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=bg_mask,
        )

        if pts_prev is None or len(pts_prev) < 6:
            self.prev_gray = gray
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, 0, False), self.cum_affine.copy()

        pts_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, pts_prev, None, winSize=(21, 21), maxLevel=3
        )
        good = (status.ravel() == 1)
        p0 = pts_prev[good].reshape(-1, 2)
        p1 = pts_curr[good].reshape(-1, 2)

        if len(p0) < 6:
            self.prev_gray = gray
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, 0, False), self.cum_affine.copy()

        M, inliers = cv2.estimateAffinePartial2D(
            p0, p1, method=cv2.RANSAC, ransacReprojThreshold=self.ransac_reproj_thresh
        )
        self.prev_gray = gray

        if M is None or inliers is None:
            return MotionEstimate(0.0, 0.0, 0.0, 1.0, 0, False), self.cum_affine.copy()

        dx = float(M[0, 2])
        dy = float(M[1, 2])
        scale = float(np.hypot(M[0, 0], M[1, 0]))
        theta = float(np.arctan2(M[1, 0], M[0, 0]))
        n_inliers = int(inliers.sum())

        # Invert frame-to-frame camera motion to map current points back to reference frame 0
        M_3x3 = np.vstack([M, [0.0, 0.0, 1.0]])
        try:
            M_inv = np.linalg.inv(M_3x3)
            self.cum_affine = self.cum_affine @ M_inv
        except np.linalg.LinAlgError:
            pass

        shift_mag = float(np.hypot(dx, dy))
        est = MotionEstimate(
            dx=dx,
            dy=dy,
            dtheta_rad=theta,
            dscale=scale,
            n_inliers=n_inliers,
            is_scope_repositioning=shift_mag >= self.scope_shift_px_thresh,
        )
        return est, self.cum_affine.copy()


def compensate_point(pt_xy: Tuple[float, float], cum_affine: np.ndarray) -> Tuple[float, float]:
    """Project a 2D pixel coordinate into the motion-compensated frame-0 coordinate system."""
    vec = np.array([pt_xy[0], pt_xy[1], 1.0], dtype=np.float64)
    mapped = cum_affine @ vec
    return float(mapped[0]), float(mapped[1])
