"""End-to-end NeuroSurgQuant Phase 1 CLI pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import compute_bleed_proxy, extract_frame_and_window_features
from src.instrument_track import ColorContourTipTracker
from src.motion_comp import MicroscopeMotionCompensator, compensate_point
from src.qc_preprocess import assess_frame_quality, compute_vignette_mask, probe_video, summarize_qc


def run_pipeline(video_path: Path, out_dir: Path, cfg: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = probe_video(video_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {video_path}")

    tracker = ColorContourTipTracker(
        min_area_px=cfg["tracking"]["min_tool_area_px"],
        max_tools=cfg["tracking"]["max_tools"],
    )
    moco = MicroscopeMotionCompensator(
        max_corners=cfg["motion_compensation"]["max_corners"],
        quality_level=cfg["motion_compensation"]["quality_level"],
        min_distance=cfg["motion_compensation"]["min_distance"],
        ransac_reproj_thresh=cfg["motion_compensation"]["ransac_reproj_thresh"],
        scope_shift_px_thresh=cfg["motion_compensation"]["scope_shift_px_thresh"],
    )

    preview_path = out_dir / "annotated_preview.mp4"
    writer = cv2.VideoWriter(
        str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, (meta.width, meta.height)
    )

    qualities = []
    frame_rows = []
    fov_mask = None
    frame_idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fov_mask is None:
            fov_mask = compute_vignette_mask(frame)

        q = assess_frame_quality(
            frame,
            frame_idx=frame_idx,
            fps=meta.fps,
            fov_mask=fov_mask,
            blur_min=cfg["qc"]["blur_laplacian_min"],
            glare_v_thresh=cfg["qc"]["glare_v_thresh"],
            glare_s_max=cfg["qc"]["glare_s_max"],
        )
        qualities.append(q)

        dets, tool_mask = tracker.detect_and_track(frame, fov_mask)
        motion, cum_affine = moco.step(frame, fov_mask, tool_mask)
        bleed_proxy = compute_bleed_proxy(
            frame, fov_mask, ratio_thresh=cfg["features"]["bleed_red_ratio_thresh"]
        )

        row = {
            "frame_idx": frame_idx,
            "timestamp_sec": q.timestamp_sec,
            "left_present": 0,
            "left_mc_x": 0.0,
            "left_mc_y": 0.0,
            "right_present": 0,
            "right_mc_x": 0.0,
            "right_mc_y": 0.0,
            "bleed_proxy": bleed_proxy,
            "scope_reposition": int(motion.is_scope_repositioning),
        }

        vis = frame.copy()
        for d in dets:
            mc_x, mc_y = compensate_point((d.tip_x, d.tip_y), cum_affine)
            side = "left" if d.track_id == 0 else "right"
            row[f"{side}_present"] = 1
            row[f"{side}_mc_x"] = mc_x
            row[f"{side}_mc_y"] = mc_y
            color = (0, 255, 255) if side == "left" else (0, 255, 0)
            cv2.circle(vis, (int(d.tip_x), int(d.tip_y)), 6, color, -1)
            cv2.putText(
                vis,
                f"{side}_tip",
                (int(d.tip_x) + 8, int(d.tip_y) - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )

        cv2.putText(
            vis,
            f"t={q.timestamp_sec:.2f}s | bleed={bleed_proxy:.2f} | scope_move={motion.is_scope_repositioning}",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        writer.write(vis)
        frame_rows.append(row)
        frame_idx += 1

    cap.release()
    writer.release()

    raw_df = pd.DataFrame(frame_rows)
    feats = extract_frame_and_window_features(
        raw_df,
        fps=meta.fps,
        resample_hz=cfg["video"]["resample_hz"],
        smooth_window=cfg["tracking"]["smooth_window_frames"],
        smooth_polyorder=cfg["tracking"]["smooth_polyorder"],
        window_sec=cfg["features"]["window_sec"],
        step_sec=cfg["features"]["step_sec"],
        active_vel_thresh=cfg["features"]["active_vel_thresh_px_s"],
    )

    qc_report = summarize_qc(meta, qualities)
    (out_dir / "qc_report.json").write_text(json.dumps(qc_report, indent=2))
    feats["timeseries_20hz"].to_csv(out_dir / "timeseries_20hz.csv", index=False)
    feats["window_summary"].to_csv(out_dir / "window_summary.csv", index=False)

    # Diagnostic 3-panel plot
    ts = feats["timeseries_20hz"]
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(ts["timestamp_sec"], ts["left_speed_px_s"], label="Left tip speed (px/s)")
    axes[0].plot(ts["timestamp_sec"], ts["right_speed_px_s"], label="Right tip speed (px/s)")
    axes[0].set_ylabel("Speed (px/s)")
    axes[0].set_title("NeuroSurgQuant Phase 1: Motion-Compensated Microsurgical Kinematics")
    axes[0].legend(loc="upper right")

    axes[1].plot(ts["timestamp_sec"], ts["bleed_proxy"], color="crimson", label="Red-out / bleed proxy")
    axes[1].set_ylabel("Bleed Fraction")
    axes[1].legend(loc="upper right")

    axes[2].step(ts["timestamp_sec"], ts["scope_reposition"], where="post", color="navy", label="Scope repositioning")
    axes[2].set_ylabel("Scope Move")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")

    plt.tight_layout()
    fig.savefig(out_dir / "summary_plot.png", dpi=150)
    plt.close(fig)
    print(f"Pipeline complete. Outputs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NeuroSurgQuant Phase 1 pipeline.")
    parser.add_argument("--video", type=Path, required=True, help="Path to input MP4 video.")
    parser.add_argument("--out", type=Path, default=Path("outputs/run"), help="Output directory.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    args = parser.parse_args()

    cfg_data = yaml.safe_load(args.config.read_text())
    run_pipeline(args.video, args.out, cfg_data)
