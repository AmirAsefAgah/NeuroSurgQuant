"""Gap-aware, offline image-space kinematics and window summaries."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def compute_bleed_proxy(
    frame_bgr: np.ndarray, fov_mask: np.ndarray, ratio_thresh: float = 1.45
) -> float:
    """Deprecated raw RGB red-ratio proxy kept only for legacy compatibility."""
    valid = fov_mask > 0
    if not np.any(valid):
        return 0.0
    b, g, r = cv2.split(frame_bgr.astype(np.float32))
    denom = np.maximum((g + b) * 0.5, 1.0)
    red_ratio = r / denom
    red_mask = (red_ratio > ratio_thresh) & (r > 60.0) & valid
    return float(red_mask.sum()) / float(valid.sum())


def compute_lab_redness_proxy(
    frame_bgr: np.ndarray,
    fov_mask: np.ndarray,
    glare_mask: np.ndarray,
    a_star_thresh: float = 165.0,
) -> float:
    """Return the red-pixel fraction of the field after excluding glare."""
    valid = (fov_mask > 0) & (glare_mask == 0)
    if not valid.any():
        return float("nan")

    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    lightness, a_star, _ = cv2.split(lab)
    blue, green, red = cv2.split(frame_bgr.astype(np.int16))
    red_dominant = red - np.maximum(blue, green) > 90
    mask = valid & red_dominant & (a_star >= a_star_thresh) & (lightness >= 25) & (lightness <= 170)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    filtered = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    filtered = cv2.morphologyEx(filtered, cv2.MORPH_CLOSE, kernel)
    return float(np.count_nonzero(filtered & valid)) / float(valid.sum())


def _smooth_series(arr: np.ndarray, window: int = 7, polyorder: int = 2) -> np.ndarray:
    if len(arr) < window or window % 2 == 0 or window <= polyorder:
        return arr.copy()
    return savgol_filter(arr, window_length=window, polyorder=polyorder, mode="interp")


def kalman_rts_smooth_2d(
    xy: np.ndarray,
    dt: float,
    process_noise: float = 250.0,
    meas_noise: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Constant-velocity 2D Kalman filter + Rauch-Tung-Striebel (RTS) backward smoother."""
    n = len(xy)
    if n < 2:
        zeros = np.zeros_like(xy, dtype=np.float64)
        return xy.astype(np.float64).copy(), zeros, zeros

    # State: [x, y, vx, vy]
    F = np.array(
        [
            [1.0, 0.0, dt, 0.0],
            [0.0, 1.0, 0.0, dt],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    q = process_noise
    Q = q * np.array(
        [
            [dt**4 / 4.0, 0.0, dt**3 / 2.0, 0.0],
            [0.0, dt**4 / 4.0, 0.0, dt**3 / 2.0],
            [dt**3 / 2.0, 0.0, dt**2, 0.0],
            [0.0, dt**3 / 2.0, 0.0, dt**2],
        ],
        dtype=np.float64,
    )
    R = np.eye(2, dtype=np.float64) * meas_noise

    x_filt = np.zeros((n, 4), dtype=np.float64)
    P_filt = np.zeros((n, 4, 4), dtype=np.float64)
    x_pred = np.zeros((n, 4), dtype=np.float64)
    P_pred = np.zeros((n, 4, 4), dtype=np.float64)

    v0 = (xy[1] - xy[0]) / max(dt, 1e-6)
    x_curr = np.array([xy[0, 0], xy[0, 1], v0[0], v0[1]], dtype=np.float64)
    P_curr = np.diag([meas_noise, meas_noise, 100.0, 100.0])

    for k in range(n):
        if k > 0:
            x_curr = F @ x_filt[k - 1]
            P_curr = F @ P_filt[k - 1] @ F.T + Q
        x_pred[k] = x_curr
        P_pred[k] = P_curr

        z = xy[k]
        innov = z - H @ x_curr
        S = H @ P_curr @ H.T + R
        K = P_curr @ H.T @ np.linalg.inv(S)
        x_filt[k] = x_curr + K @ innov
        P_filt[k] = (np.eye(4) - K @ H) @ P_curr

    # RTS backward smoothing pass
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()
    for k in range(n - 2, -1, -1):
        C = P_filt[k] @ F.T @ np.linalg.inv(P_pred[k + 1] + 1e-9 * np.eye(4))
        x_smooth[k] = x_filt[k] + C @ (x_smooth[k + 1] - x_pred[k + 1])
        P_smooth[k] = P_filt[k] + C @ (P_smooth[k + 1] - P_pred[k + 1]) @ C.T

    pos = x_smooth[:, :2]
    vel = x_smooth[:, 2:4]
    acc = np.column_stack([np.gradient(vel[:, 0], dt), np.gradient(vel[:, 1], dt)]) if n >= 3 else np.zeros_like(vel)
    return pos, vel, acc


def _find_contiguous_segments(segment_ids: np.ndarray, min_len: int) -> List[Tuple[int, int]]:
    """Return same-trajectory runs, with negative IDs reserved for missing samples."""
    if len(segment_ids) == 0:
        return []
    boundaries = np.r_[0, np.flatnonzero(np.diff(segment_ids)) + 1, len(segment_ids)]
    return [
        (int(start), int(end))
        for start, end in zip(boundaries[:-1], boundaries[1:])
        if segment_ids[start] >= 0 and end - start >= min_len
    ]


def _dimensionless_jerk(vx: np.ndarray, vy: np.ndarray, dt: float) -> float:
    """Compute negative velocity-normalized jerk on a contiguous valid trajectory segment."""
    speed = np.hypot(vx, vy)
    v_peak = float(np.max(speed)) if len(speed) else 0.0
    if v_peak < 1e-3 or len(speed) < 5:
        return 0.0
    ax = np.gradient(vx, dt)
    ay = np.gradient(vy, dt)
    jx = np.gradient(ax, dt)
    jy = np.gradient(ay, dt)
    jerk_sq = jx**2 + jy**2
    duration = (len(speed) - 1) * dt
    integral = (
        float(np.trapezoid(jerk_sq, dx=dt))
        if hasattr(np, "trapezoid")
        else float(np.trapz(jerk_sq, dx=dt))
    )
    return -((duration**3) / (v_peak**2)) * integral


def _segment_aware_dlj(
    vx: np.ndarray,
    vy: np.ndarray,
    segment_ids: np.ndarray,
    dt: float,
    min_segment_samples: int = 10,
) -> float:
    """Compute duration-weighted DLJ strictly over contiguous valid segments >= min_segment_samples."""
    segs = _find_contiguous_segments(segment_ids, min_len=min_segment_samples)
    if not segs:
        return float("nan")
    dljs, weights = [], []
    for s, e in segs:
        seg_vx = vx[s:e]
        seg_vy = vy[s:e]
        if np.any(np.isnan(seg_vx)) or np.any(np.isnan(seg_vy)):
            continue
        val = _dimensionless_jerk(seg_vx, seg_vy, dt)
        dljs.append(val)
        weights.append(float(e - s))
    if not dljs:
        return float("nan")
    return float(np.average(dljs, weights=weights))


def _compute_path_length_and_ang_disp(
    x: np.ndarray,
    y: np.ndarray,
    segment_ids: np.ndarray,
    min_segment_samples: int = 3,
    min_step_px: float = 0.25,
) -> Tuple[float, float]:
    """Compute path length and normalized angular displacement within trajectories."""
    segs = _find_contiguous_segments(segment_ids, min_len=min_segment_samples)
    if not segs:
        return float("nan"), float("nan")
    total_path = 0.0
    total_ang_disp = 0.0
    for s, e in segs:
        sx, sy = x[s:e], y[s:e]
        if np.any(np.isnan(sx)) or np.any(np.isnan(sy)):
            continue
        dx = np.diff(sx)
        dy = np.diff(sy)
        step = np.hypot(dx, dy)
        total_path += float(np.sum(step))

        moving = step >= min_step_px
        if np.sum(moving) >= 2:
            headings = np.arctan2(dy[moving], dx[moving])
            dtheta = np.diff(np.unwrap(headings))
            total_ang_disp += float(np.sum(np.abs(dtheta)))

    norm_ang_disp = total_ang_disp / max(total_path, 1e-6) if total_path > 1e-6 else 0.0
    return total_path, norm_ang_disp


def _estimate_scale_px_per_unit(
    df: pd.DataFrame,
    px_per_mm: Optional[float] = None,
    shaft_width_prior_range: Tuple[float, float] = (20.0, 60.0),
    default_shaft_width_px: float = 32.0,
) -> Tuple[float, str]:
    """Choose an explicit calibration or an image-space shaft-width scale."""
    if px_per_mm is not None and np.isfinite(px_per_mm) and px_per_mm > 0:
        return float(px_per_mm), "mm"

    sw_vals: List[float] = []
    for col in ("left_shaft_width_px", "right_shaft_width_px"):
        if col in df.columns:
            vals = df[col].dropna().to_numpy(dtype=np.float64)
            vals = vals[(vals >= shaft_width_prior_range[0]) & (vals <= shaft_width_prior_range[1])]
            if len(vals):
                sw_vals.append(float(np.median(vals)))
    if sw_vals:
        return float(np.median(sw_vals)), "shaft_width"
    return float(default_shaft_width_px), "shaft_width"


def _microscope_adjustment_intervals(
    timestamps: np.ndarray, scope_flags: np.ndarray
) -> Tuple[int, float, float]:
    """Summarize onsets of heuristic scope flags in the sampled window."""
    flags = (scope_flags > 0).astype(int)
    onsets = np.where(np.diff(np.concatenate([[0], flags])) == 1)[0]
    count = int(len(onsets))
    if count < 2:
        return count, float("nan"), float("nan")
    intervals = np.diff(timestamps[onsets])
    return count, float(np.median(intervals)), float(np.max(intervals))


def extract_frame_and_window_features(
    raw_df: pd.DataFrame,
    fps: float,
    resample_hz: float = 20.0,
    smooth_window: int = 7,
    smooth_polyorder: int = 2,
    window_sec: float = 5.0,
    step_sec: float = 2.5,
    active_vel_thresh: float = 8.0,
    smoother: str = "kalman_rts",
    max_gap_bridge_sec: float = 0.15,
    min_segment_samples: int = 10,
    px_per_mm: Optional[float] = None,
) -> Dict[str, pd.DataFrame]:
    """Convert per-frame motion-compensated tool coordinates into gap-aware 20 Hz kinematics."""
    if raw_df.empty:
        raise ValueError("Feature extraction requires at least one frame.")
    if not all(np.isfinite(v) and v > 0 for v in (resample_hz, window_sec, step_sec)):
        raise ValueError("Resampling frequency, window size and step size must be positive.")
    if smoother not in {"kalman_rts", "savgol"}:
        raise ValueError(f"Unrecognized trajectory smoother: {smoother}")
    df = raw_df.sort_values("timestamp_sec").reset_index(drop=True)
    raw_t = df["timestamp_sec"].to_numpy(dtype=np.float64)
    if not np.isfinite(raw_t).all() or np.any(np.diff(raw_t) <= 0):
        raise ValueError("Feature timestamps must be finite and unique.")
    clock_segments = df.get("motion_segment", pd.Series(0, index=df.index)).to_numpy()
    motion_valid = df.get("motion_valid", pd.Series(True, index=df.index)).astype(bool).to_numpy()
    t_start, t_end = raw_t[0], raw_t[-1]
    grid_t = np.arange(t_start, t_end + 1e-9, 1.0 / resample_hz)
    dt = 1.0 / resample_hz
    n_grid = len(grid_t)

    px_per_unit, norm_unit = _estimate_scale_px_per_unit(df, px_per_mm=px_per_mm)
    resampled = pd.DataFrame({"timestamp_sec": grid_t})
    resampled["norm_scale_px_per_unit"] = px_per_unit
    resampled["norm_unit"] = norm_unit

    for side in ["left", "right"]:
        x_col, y_col = f"{side}_mc_x", f"{side}_mc_y"
        pres_col = f"{side}_present"
        valid_raw = (
            df[pres_col].astype(bool).to_numpy()
            & motion_valid
            & np.isfinite(df[[x_col, y_col]].to_numpy(dtype=float)).all(axis=1)
        )
        track_ids = df.get(f"{side}_track_id", pd.Series(0, index=df.index)).to_numpy()

        x_out = np.full(n_grid, np.nan, dtype=np.float64)
        y_out = np.full(n_grid, np.nan, dtype=np.float64)
        vx_out = np.full(n_grid, np.nan, dtype=np.float64)
        vy_out = np.full(n_grid, np.nan, dtype=np.float64)
        speed_out = np.full(n_grid, np.nan, dtype=np.float64)
        acc_out = np.full(n_grid, np.nan, dtype=np.float64)
        grid_segments = np.full(n_grid, -1, dtype=int)

        if np.sum(valid_raw) >= 2:
            vt = raw_t[valid_raw]
            vx_raw = df.loc[valid_raw, x_col].to_numpy(dtype=np.float64)
            vy_raw = df.loc[valid_raw, y_col].to_numpy(dtype=np.float64)

            valid_ids = track_ids[valid_raw]
            valid_segments = clock_segments[valid_raw]
            break_here = (
                (np.diff(vt) > max_gap_bridge_sec + 1e-9)
                | (valid_ids[1:] != valid_ids[:-1])
                | (valid_segments[1:] != valid_segments[:-1])
            )
            split_indices = np.flatnonzero(break_here) + 1
            for segment_id, idx_seg in enumerate(np.split(np.arange(len(vt)), split_indices)):
                if len(idx_seg) < 2:
                    continue
                t0_seg, t1_seg = vt[idx_seg[0]], vt[idx_seg[-1]]
                g_mask = (grid_t >= t0_seg - 1e-9) & (grid_t <= t1_seg + 1e-9)
                g_idx = np.where(g_mask)[0]
                if len(g_idx) < 2:
                    continue

                gx = np.interp(grid_t[g_idx], vt[idx_seg], vx_raw[idx_seg])
                gy = np.interp(grid_t[g_idx], vt[idx_seg], vy_raw[idx_seg])

                if smoother == "kalman_rts":
                    pos_s, vel_s, acc_s = kalman_rts_smooth_2d(np.column_stack([gx, gy]), dt=dt)
                    sx, sy = pos_s[:, 0], pos_s[:, 1]
                    svx, svy = vel_s[:, 0], vel_s[:, 1]
                    sacc = np.hypot(acc_s[:, 0], acc_s[:, 1])
                else:
                    sx = _smooth_series(gx, smooth_window, smooth_polyorder)
                    sy = _smooth_series(gy, smooth_window, smooth_polyorder)
                    svx = np.gradient(sx, dt)
                    svy = np.gradient(sy, dt)
                    sax = np.gradient(svx, dt)
                    say = np.gradient(svy, dt)
                    sacc = np.hypot(sax, say)

                grid_segments[g_idx] = segment_id
                x_out[g_idx] = sx
                y_out[g_idx] = sy
                vx_out[g_idx] = svx
                vy_out[g_idx] = svy
                speed_out[g_idx] = np.hypot(svx, svy)
                acc_out[g_idx] = sacc

        resampled[f"{side}_present"] = (grid_segments >= 0).astype(int)
        resampled[f"{side}_trajectory_id"] = grid_segments
        resampled[f"{side}_mc_x"] = x_out
        resampled[f"{side}_mc_y"] = y_out
        resampled[f"{side}_vx"] = vx_out
        resampled[f"{side}_vy"] = vy_out
        resampled[f"{side}_speed_px_s"] = speed_out
        resampled[f"{side}_speed_norm_s"] = speed_out / px_per_unit
        resampled[f"{side}_acc_px_s2"] = acc_out

    inter_dist_px = np.hypot(
        resampled["left_mc_x"] - resampled["right_mc_x"],
        resampled["left_mc_y"] - resampled["right_mc_y"],
    )
    resampled["inter_tool_tip_dist_px"] = inter_dist_px
    resampled["inter_tool_tip_dist_norm"] = inter_dist_px / px_per_unit

    # v0.1 inputs named this area fraction bleed_proxy.
    redness_col = "redness_proxy" if "redness_proxy" in df.columns else "bleed_proxy"
    resampled["redness_proxy"] = np.interp(grid_t, raw_t, df[redness_col])
    resampled["scope_reposition"] = (
        np.interp(grid_t, df["timestamp_sec"], df["scope_reposition"].astype(float)) > 0.5
    ).astype(int)

    # Sliding-window summaries
    win_rows: List[Dict] = []
    w_start = t_start
    while w_start + 1e-6 < t_end:
        w_end = min(w_start + window_sec, t_end)
        sub = resampled[(resampled["timestamp_sec"] >= w_start) & (resampled["timestamp_sec"] <= w_end)]
        if len(sub) >= 5:
            l_pres = (sub["left_present"] == 1).to_numpy()
            r_pres = (sub["right_present"] == 1).to_numpy()
            l_segments = sub["left_trajectory_id"].to_numpy()
            r_segments = sub["right_trajectory_id"].to_numpy()
            l_active = l_pres & (sub["left_speed_px_s"].to_numpy() > active_vel_thresh)
            r_active = r_pres & (sub["right_speed_px_s"].to_numpy() > active_vel_thresh)

            simultaneous_activity = float(np.mean(l_active & r_active))
            duty_cycle = float(np.mean(l_active | r_active))
            any_pres = l_pres | r_pres
            idle_frac = float(np.mean(~(l_active | r_active)[any_pres])) if any_pres.any() else float("nan")

            dlj_l = _segment_aware_dlj(
                sub["left_vx"].to_numpy(), sub["left_vy"].to_numpy(), l_segments, dt, min_segment_samples
            )
            dlj_r = _segment_aware_dlj(
                sub["right_vx"].to_numpy(), sub["right_vy"].to_numpy(), r_segments, dt, min_segment_samples
            )

            l_path_px, l_ang_disp = _compute_path_length_and_ang_disp(
                sub["left_mc_x"].to_numpy(), sub["left_mc_y"].to_numpy(), l_segments
            )
            r_path_px, r_ang_disp = _compute_path_length_and_ang_disp(
                sub["right_mc_x"].to_numpy(), sub["right_mc_y"].to_numpy(), r_segments
            )

            both_sub = l_pres & r_pres
            mean_inter_px = (
                float(sub.loc[both_sub, "inter_tool_tip_dist_px"].mean())
                if np.any(both_sub)
                else float("nan")
            )
            adj_count, adj_med_int, adj_max_int = _microscope_adjustment_intervals(
                sub["timestamp_sec"].to_numpy(), sub["scope_reposition"].to_numpy()
            )

            l_mean_spd = float(sub["left_speed_px_s"].mean())
            r_mean_spd = float(sub["right_speed_px_s"].mean())

            win_rows.append(
                {
                    "window_start_sec": round(w_start, 2),
                    "window_end_sec": round(w_end, 2),
                    "norm_unit": norm_unit,
                    "left_mean_speed_px_s": l_mean_spd,
                    "right_mean_speed_px_s": r_mean_spd,
                    "left_mean_speed_norm_s": l_mean_spd / px_per_unit,
                    "right_mean_speed_norm_s": r_mean_spd / px_per_unit,
                    "left_dlj": dlj_l,
                    "right_dlj": dlj_r,
                    "left_path_length_px": l_path_px,
                    "right_path_length_px": r_path_px,
                    "left_path_length_norm": l_path_px / px_per_unit,
                    "right_path_length_norm": r_path_px / px_per_unit,
                    "left_norm_angular_disp_rad_per_px": l_ang_disp,
                    "right_norm_angular_disp_rad_per_px": r_ang_disp,
                    "mean_inter_tool_tip_dist_px": mean_inter_px,
                    "mean_inter_tool_tip_dist_norm": mean_inter_px / px_per_unit if not np.isnan(mean_inter_px) else float("nan"),
                    "idle_time_frac": float(np.clip(idle_frac, 0.0, 1.0)),
                    "bimanual_coord_index": simultaneous_activity,
                    "active_duty_cycle": duty_cycle,
                    "mean_redness_proxy": float(sub["redness_proxy"].mean()),
                    "scope_reposition_frac": float(sub["scope_reposition"].mean()),
                    "microscope_adj_count": adj_count,
                    "microscope_adj_median_interval_sec": adj_med_int,
                    "microscope_adj_max_interval_sec": adj_max_int,
                }
            )
        if w_end >= t_end:
            break
        w_start += step_sec

    return {"timeseries_20hz": resampled, "window_summary": pd.DataFrame(win_rows)}
