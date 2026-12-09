"""Extract image-space kinematics and exploratory instrument-activity and red-out proxies."""

from __future__ import annotations

from typing import Dict, List

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def compute_bleed_proxy(
    frame_bgr: np.ndarray, fov_mask: np.ndarray, ratio_thresh: float = 1.45
) -> float:
    """Return the fraction of active FOV pixels exceeding the red ratio and intensity thresholds.

    This colour-based red-out proxy cannot establish the presence or severity of hemorrhage.
    """
    valid = fov_mask > 0
    if not np.any(valid):
        return 0.0
    b, g, r = cv2.split(frame_bgr.astype(np.float32))
    denom = np.maximum((g + b) * 0.5, 1.0)
    red_ratio = r / denom
    red_mask = (red_ratio > ratio_thresh) & (r > 60.0) & valid
    return float(red_mask.sum()) / float(valid.sum())


def _smooth_series(arr: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    if len(arr) < window or window % 2 == 0 or window <= polyorder:
        return arr
    return savgol_filter(arr, window_length=window, polyorder=polyorder, mode="interp")


def _dimensionless_jerk(vx: np.ndarray, vy: np.ndarray, dt: float) -> float:
    """Compute negative velocity-normalized jerk from sampled velocity components.

    DLJ = -(T**3 / v_peak**2) times the time integral of squared jerk,
    where T is the elapsed time between the first and last samples and v_peak
    is the peak speed. The normalization (s**5/px**2) cancels the integral's
    units (px**2/s**5). Clinical interpretation would require separate validation.
    """
    speed = np.hypot(vx, vy)
    v_peak = float(np.max(speed)) if len(speed) else 0.0
    if v_peak < 1e-3 or len(speed) < 5:
        return 0.0
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    jerk_sq = jx ** 2 + jy ** 2
    duration = (len(speed) - 1) * dt
    integral = float(np.trapezoid(jerk_sq, dx=dt)) if hasattr(np, "trapezoid") else float(np.trapz(jerk_sq, dx=dt))
    return -((duration ** 3) / (v_peak ** 2)) * integral


def extract_frame_and_window_features(
    raw_df: pd.DataFrame,
    fps: float,
    resample_hz: float = 20.0,
    smooth_window: int = 7,
    smooth_polyorder: int = 2,
    window_sec: float = 5.0,
    step_sec: float = 2.5,
    active_vel_thresh: float = 8.0,
) -> Dict[str, pd.DataFrame]:
    """
    Convert per-frame motion-compensated tool coordinates into:
    1) A kinematic time series on a configurable grid (20 Hz by default).
    2) Sliding-window summaries including DLJ and a simultaneous instrument-activity proxy.
    """
    df = raw_df.sort_values("timestamp_sec").reset_index(drop=True).copy()
    t_end = float(df["timestamp_sec"].max()) if len(df) else 0.0
    grid_t = np.arange(0.0, t_end + 1e-9, 1.0 / resample_hz)
    dt = 1.0 / resample_hz

    resampled = pd.DataFrame({"timestamp_sec": grid_t})

    # Interpolate tool trajectories and presence onto the configured grid.
    for side in ["left", "right"]:
        x_col, y_col = f"{side}_mc_x", f"{side}_mc_y"
        pres_col = f"{side}_present"
        valid = df[pres_col].astype(bool)
        if valid.sum() >= 2:
            x_interp = np.interp(grid_t, df.loc[valid, "timestamp_sec"], df.loc[valid, x_col])
            y_interp = np.interp(grid_t, df.loc[valid, "timestamp_sec"], df.loc[valid, y_col])
            x_sm = _smooth_series(x_interp, smooth_window, smooth_polyorder)
            y_sm = _smooth_series(y_interp, smooth_window, smooth_polyorder)
            vx = np.gradient(x_sm, dt)
            vy = np.gradient(y_sm, dt)
            speed = np.hypot(vx, vy)
        else:
            x_sm = np.zeros_like(grid_t)
            y_sm = np.zeros_like(grid_t)
            vx = np.zeros_like(grid_t)
            vy = np.zeros_like(grid_t)
            speed = np.zeros_like(grid_t)

        # Nearest-neighbor presence mask
        pres_grid = np.interp(grid_t, df["timestamp_sec"], df[pres_col].astype(float)) > 0.5
        resampled[f"{side}_present"] = pres_grid.astype(int)
        resampled[f"{side}_mc_x"] = x_sm
        resampled[f"{side}_mc_y"] = y_sm
        resampled[f"{side}_vx"] = vx * pres_grid
        resampled[f"{side}_vy"] = vy * pres_grid
        resampled[f"{side}_speed_px_s"] = speed * pres_grid

    resampled["bleed_proxy"] = np.interp(grid_t, df["timestamp_sec"], df["bleed_proxy"])
    resampled["scope_reposition"] = (
        np.interp(grid_t, df["timestamp_sec"], df["scope_reposition"].astype(float)) > 0.5
    ).astype(int)

    # Summarize kinematics and exploratory proxies within each window.
    win_rows: List[Dict] = []
    w_start = 0.0
    while w_start + 1e-6 < t_end:
        w_end = min(w_start + window_sec, t_end)
        sub = resampled[(resampled["timestamp_sec"] >= w_start) & (resampled["timestamp_sec"] <= w_end)]
        if len(sub) >= 5:
            l_active = (sub["left_present"] == 1) & (sub["left_speed_px_s"] > active_vel_thresh)
            r_active = (sub["right_present"] == 1) & (sub["right_speed_px_s"] > active_vel_thresh)
            simultaneous_activity = float((l_active & r_active).mean())
            duty_cycle = float((l_active | r_active).mean())
            dlj_l = _dimensionless_jerk(sub["left_vx"].to_numpy(), sub["left_vy"].to_numpy(), dt)
            dlj_r = _dimensionless_jerk(sub["right_vx"].to_numpy(), sub["right_vy"].to_numpy(), dt)
            win_rows.append(
                {
                    "window_start_sec": round(w_start, 2),
                    "window_end_sec": round(w_end, 2),
                    "left_mean_speed_px_s": float(sub["left_speed_px_s"].mean()),
                    "right_mean_speed_px_s": float(sub["right_speed_px_s"].mean()),
                    "left_dlj": dlj_l,
                    "right_dlj": dlj_r,
                    "bimanual_coord_index": simultaneous_activity,
                    "active_duty_cycle": duty_cycle,
                    "mean_bleed_proxy": float(sub["bleed_proxy"].mean()),
                    "scope_reposition_frac": float(sub["scope_reposition"].mean()),
                }
            )
        if w_end >= t_end:
            break
        w_start += step_sec

    return {"timeseries_20hz": resampled, "window_summary": pd.DataFrame(win_rows)}
