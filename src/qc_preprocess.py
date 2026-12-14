"""Video metadata, field-of-view quality checks and glare-aware preprocessing."""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np


@dataclass
class VideoMetadata:
    path: str
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int
    codec: str


@dataclass
class FrameQuality:
    frame_idx: int
    timestamp_sec: float
    laplacian_var: float
    is_blurry: bool
    glare_fraction: float
    mean_luminance: float


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Inspect video stream metadata using ffprobe with OpenCV fallback."""
    path_str = str(video_path)
    try:
        cmd = [
            "ffprobe",
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-show_streams",
            "-show_format",
            path_str,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT, text=True)
        info = json.loads(out)
        v_stream = next(s for s in info["streams"] if s["codec_type"] == "video")
        num, den = map(float, v_stream["r_frame_rate"].split("/"))
        fps = num / den if den else 25.0
        duration = float(info.get("format", {}).get("duration", 0.0))
        nb_frames = int(v_stream.get("nb_frames") or round(duration * fps))
        return VideoMetadata(
            path=path_str,
            width=int(v_stream["width"]),
            height=int(v_stream["height"]),
            fps=fps,
            duration_sec=duration,
            frame_count=nb_frames,
            codec=str(v_stream.get("codec_name", "unknown")),
        )
    except Exception:
        cap = cv2.VideoCapture(path_str)
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {path_str}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        return VideoMetadata(
            path=path_str,
            width=w,
            height=h,
            fps=fps,
            duration_sec=n_frames / max(fps, 1e-6),
            frame_count=n_frames,
            codec="opencv_fallback",
        )


def compute_vignette_mask(frame_bgr: np.ndarray, black_thresh: int = 15) -> np.ndarray:
    """Estimate active circular microscope field-of-view mask (255=active, 0=border)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mask = (gray > black_thresh).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return mask


def detect_specular_glare_mask(
    frame_bgr: np.ndarray,
    fov_mask: np.ndarray | None = None,
    glare_v_thresh: int = 245,
    glare_s_max: int = 25,
    dilate_px: int = 3,
) -> np.ndarray:
    """Detect specular reflection hotspots inside the microscope FOV (255=glare, 0=clean)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    glare = (hsv[:, :, 2] >= glare_v_thresh) & (hsv[:, :, 1] <= glare_s_max)
    if fov_mask is not None:
        glare = glare & (fov_mask > 0)
    mask = glare.astype(np.uint8) * 255
    if dilate_px > 0 and np.any(mask):
        k = 2 * dilate_px + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.dilate(mask, kernel, iterations=1)
        if fov_mask is not None:
            mask = cv2.bitwise_and(mask, fov_mask)
    return mask


def apply_clahe_lab(
    frame_bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (8, 8),
    fov_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Contrast Limited Adaptive Histogram Equalization (CLAHE) on CIE Lab L-channel."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2BGR)
    if fov_mask is not None:
        out = out.copy()
        out[fov_mask == 0] = 0
    return out


def inpaint_specular_glare(
    frame_bgr: np.ndarray,
    glare_mask: np.ndarray,
    inpaint_radius: int = 3,
    max_glare_fraction: float = 0.25,
) -> np.ndarray:
    """Suppress specular glare via fast Telea inpainting when glare area is bounded."""
    if not np.any(glare_mask):
        return frame_bgr
    frac = float(np.count_nonzero(glare_mask)) / max(float(glare_mask.size), 1.0)
    if frac > max_glare_fraction:
    # Avoid heavy inpainting artifacts on severely overexposed frames
        return frame_bgr
    return cv2.inpaint(frame_bgr, glare_mask, inpaintRadius=inpaint_radius, flags=cv2.INPAINT_TELEA)


def preprocess_frame(
    frame_bgr: np.ndarray,
    fov_mask: np.ndarray | None = None,
    apply_clahe: bool = True,
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: Tuple[int, int] = (8, 8),
    glare_v_thresh: int = 245,
    glare_s_max: int = 25,
    glare_dilate_px: int = 3,
    inpaint_glare: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Glare-robust preprocessing pipeline executed before tracking and optical flow."""
    glare_mask = detect_specular_glare_mask(
        frame_bgr,
        fov_mask=fov_mask,
        glare_v_thresh=glare_v_thresh,
        glare_s_max=glare_s_max,
        dilate_px=glare_dilate_px,
    )
    out = frame_bgr
    if inpaint_glare and np.any(glare_mask):
        out = inpaint_specular_glare(out, glare_mask)
    if apply_clahe:
        out = apply_clahe_lab(
            out,
            clip_limit=clahe_clip_limit,
            tile_grid_size=clahe_tile_grid,
            fov_mask=fov_mask,
        )
    return out, glare_mask


def assess_frame_quality(
    frame_bgr: np.ndarray,
    frame_idx: int,
    fps: float,
    fov_mask: np.ndarray | None = None,
    blur_min: float = 35.0,
    glare_v_thresh: int = 245,
    glare_s_max: int = 25,
) -> FrameQuality:
    """Compute focus blur (Laplacian variance) and specular glare inside the microscope FOV."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if fov_mask is None:
        fov_mask = np.full(gray.shape, 255, dtype=np.uint8)
    valid = fov_mask > 0
    n_valid = max(int(valid.sum()), 1)

    glare_mask = detect_specular_glare_mask(
        frame_bgr,
        fov_mask=fov_mask,
        glare_v_thresh=glare_v_thresh,
        glare_s_max=glare_s_max,
        dilate_px=0,
    )
    glare_frac = float(np.count_nonzero(glare_mask)) / n_valid

    # Exclude saturated glare pixels from Laplacian focus score so glare edges don't mimic sharpness
    focus_valid = valid & (glare_mask == 0)
    if not np.any(focus_valid):
        focus_valid = valid
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_var = float(lap[focus_valid].var()) if focus_valid.any() else 0.0
    mean_lum = float(gray[valid].mean()) if valid.any() else 0.0

    return FrameQuality(
        frame_idx=frame_idx,
        timestamp_sec=frame_idx / max(fps, 1e-6),
        laplacian_var=lap_var,
        is_blurry=lap_var < blur_min,
        glare_fraction=glare_frac,
        mean_luminance=mean_lum,
    )


def summarize_qc(meta: VideoMetadata, qualities: list[FrameQuality]) -> Dict:
    """Aggregate video-level QC summary dictionary."""
    blurry_pct = 100.0 * sum(q.is_blurry for q in qualities) / max(len(qualities), 1)
    mean_glare = float(np.mean([q.glare_fraction for q in qualities])) if qualities else 0.0
    return {
        "metadata": asdict(meta),
        "frames_analyzed": len(qualities),
        "blurry_frames_pct": round(blurry_pct, 2),
        "mean_glare_fraction": round(mean_glare, 4),
    }
