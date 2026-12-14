"""End-to-end NeuroSurgQuant CLI pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Dict, List

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import __version__
from src.features import compute_bleed_proxy, compute_lab_redness_proxy, extract_frame_and_window_features
from src.instrument_track import ToolDetection, create_instrument_tracker
from src.motion_comp import MicroscopeMotionCompensator, compensate_point
from src.qc_preprocess import (
    assess_frame_quality,
    compute_vignette_mask,
    preprocess_frame,
    probe_video,
    summarize_qc,
)


def _assign_track_slots(
    detections: List[ToolDetection],
    slot_ids: Dict[str, int],
    frame_width: int,
) -> Dict[str, ToolDetection]:
    """Keep previously assigned tracks in their slots while they remain visible."""
    by_id = {d.track_id: d for d in detections}
    assigned = {slot: by_id[track_id] for slot, track_id in slot_ids.items() if track_id in by_id}
    known_ids = set(slot_ids.values())
    for detection in detections:
        if detection.track_id in known_ids:
            continue
        preferred = "left" if detection.tip_x < frame_width / 2 else "right"
        other = "right" if preferred == "left" else "left"
        for slot in (preferred, other):
            if slot not in assigned:
                assigned[slot] = detection
                slot_ids[slot] = detection.track_id
                break
    return assigned


def _write_run(video_path: Path, out_dir: Path, cfg: dict) -> dict:
    meta = probe_video(video_path)
    if not np.isfinite(meta.fps) or meta.fps <= 0 or min(meta.width, meta.height) <= 0:
        raise ValueError(f"Invalid frame rate or dimensions for {video_path}")
    tracker = create_instrument_tracker(cfg)
    mc_cfg = cfg["motion_compensation"]
    moco = MicroscopeMotionCompensator(
        max_corners=mc_cfg["max_corners"],
        quality_level=mc_cfg["quality_level"],
        min_distance=mc_cfg["min_distance"],
        ransac_reproj_thresh=mc_cfg["ransac_reproj_thresh"],
        scope_shift_px_thresh=mc_cfg["scope_shift_px_thresh"],
        scale_jump_thresh=mc_cfg.get("scale_jump_thresh", 0.035),
    )

    qc_cfg = cfg["qc"]
    features_cfg = cfg["features"]
    redness_cfg = cfg.get("redness", {})
    legacy_red_ratio = features_cfg.get("bleed_red_ratio_thresh") if "redness" not in cfg else None
    qualities = []
    frame_rows = []
    decoded_timestamps = []
    fov_mask = None
    slot_ids: Dict[str, int] = {}
    motion_segment = 0
    frame_idx = 0

    cap = cv2.VideoCapture(str(video_path))
    writer = cv2.VideoWriter()
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {video_path}")
        preview_path = out_dir / "annotated_preview.mp4"
        if not writer.open(
            str(preview_path), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, (meta.width, meta.height)
        ):
            raise RuntimeError(f"Could not create {preview_path}")
        while True:
            ok, raw_frame = cap.read()
            if not ok:
                break
            decoded_timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000)
            if fov_mask is None or not fov_mask.any():
                fov_mask = compute_vignette_mask(raw_frame)

            q = assess_frame_quality(
                raw_frame,
                frame_idx=frame_idx,
                fps=meta.fps,
                fov_mask=fov_mask,
                blur_min=qc_cfg["blur_laplacian_min"],
                glare_v_thresh=qc_cfg["glare_v_thresh"],
                glare_s_max=qc_cfg["glare_s_max"],
            )
            qualities.append(q)

            proc_frame, glare_mask = preprocess_frame(
                raw_frame,
                fov_mask=fov_mask,
                apply_clahe=qc_cfg.get("apply_clahe", True),
                clahe_clip_limit=qc_cfg.get("clahe_clip_limit", 2.0),
                glare_v_thresh=qc_cfg["glare_v_thresh"],
                glare_s_max=qc_cfg["glare_s_max"],
                glare_dilate_px=qc_cfg.get("glare_dilate_px", 3),
                inpaint_glare=qc_cfg.get("inpaint_glare", True),
            )

            dets, tool_mask = tracker.detect_and_track(proc_frame, fov_mask, glare_mask=glare_mask)
            motion, transform = moco.step(proc_frame, fov_mask, tool_mask=tool_mask, glare_mask=glare_mask)
            if not motion.is_valid:
                motion_segment += 1
            if legacy_red_ratio is None:
                redness = compute_lab_redness_proxy(
                    raw_frame, fov_mask, glare_mask, redness_cfg.get("lab_a_thresh", 165.0)
                )
            else:
                unglared = cv2.bitwise_and(fov_mask, cv2.bitwise_not(glare_mask))
                redness = compute_bleed_proxy(raw_frame, unglared, legacy_red_ratio)
            slot_dets = _assign_track_slots(dets, slot_ids, meta.width)

            row = {
                "frame_idx": frame_idx,
                "left_present": 0,
                "left_track_id": -1,
                "left_mc_x": 0.0,
                "left_mc_y": 0.0,
                "left_shaft_width_px": np.nan,
                "right_present": 0,
                "right_track_id": -1,
                "right_mc_x": 0.0,
                "right_mc_y": 0.0,
                "right_shaft_width_px": np.nan,
                "redness_proxy": redness,
                "motion_segment": motion_segment,
                "motion_valid": motion.is_valid,
                "scope_reposition": int(motion.is_scope_repositioning),
            }

            vis = raw_frame.copy()
            for side, d in slot_dets.items():
                mc_x, mc_y = compensate_point((d.tip_x, d.tip_y), transform)
                row[f"{side}_present"] = 1
                row[f"{side}_track_id"] = d.track_id
                row[f"{side}_mc_x"] = mc_x
                row[f"{side}_mc_y"] = mc_y
                row[f"{side}_shaft_width_px"] = d.shaft_width_px

                color = (0, 255, 255) if side == "left" else (0, 255, 0)
                cv2.circle(vis, (int(d.tip_x), int(d.tip_y)), 6, color, -1)
                dx_v = int(-28 * np.cos(d.orientation_rad))
                dy_v = int(-28 * np.sin(d.orientation_rad))
                cv2.arrowedLine(
                    vis,
                    (int(d.tip_x) + dx_v, int(d.tip_y) + dy_v),
                    (int(d.tip_x), int(d.tip_y)),
                    color,
                    2,
                    tipLength=0.3,
                )
                cv2.putText(
                    vis,
                    f"ID{d.track_id} ({side}) w={d.shaft_width_px:.0f}px",
                    (int(d.tip_x) + 8, int(d.tip_y) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    color,
                    1,
                )

            hud = (
                f"Frame {frame_idx} | redness proxy={redness:.3f} | scope flag={int(motion.is_scope_repositioning)}"
            )
            cv2.putText(vis, hud, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            writer.write(vis)
            frame_rows.append(row)
            frame_idx += 1

    finally:
        cap.release()
        writer.release()

    if not frame_rows:
        raise RuntimeError(f"No frames decoded from {video_path}")
    decoded_times = np.asarray(decoded_timestamps)
    if len(decoded_times) > 1 and np.isfinite(decoded_times).all() and np.all(np.diff(decoded_times) > 0):
        timestamps = decoded_times - decoded_times[0]
        timestamp_source = "opencv_decoder"
    elif len(decoded_times) == 1 or np.all(decoded_times == 0):
        timestamps = np.arange(len(frame_rows)) / meta.fps
        timestamp_source = "nominal_fps"
    else:
        raise ValueError("Decoder timestamps were inconsistent. Use a source with a monotonic frame clock.")
    raw_df = pd.DataFrame(frame_rows).assign(timestamp_sec=timestamps)
    feats = extract_frame_and_window_features(
        raw_df,
        fps=meta.fps,
        resample_hz=cfg["video"]["resample_hz"],
        smooth_window=cfg["tracking"]["smooth_window_frames"],
        smooth_polyorder=cfg["tracking"]["smooth_polyorder"],
        window_sec=features_cfg["window_sec"],
        step_sec=features_cfg["step_sec"],
        active_vel_thresh=features_cfg["active_vel_thresh_px_s"],
        smoother=features_cfg.get("smoother", "kalman_rts"),
        max_gap_bridge_sec=features_cfg.get("max_gap_bridge_sec", 0.15),
        min_segment_samples=features_cfg.get("min_segment_samples", 10),
        px_per_mm=cfg["video"].get("px_per_mm"),
    )

    qc_report = summarize_qc(meta, qualities)
    qc_report["pipeline_version"] = __version__
    qc_report["tracker_backend"] = type(tracker).__name__
    qc_report["timestamp_source"] = timestamp_source
    qc_report["resample_hz"] = cfg["video"]["resample_hz"]
    qc_report["motion_reset_frames"] = int((~raw_df["motion_valid"]).sum())
    qc_report["redness_method"] = "glare_masked_lab" if legacy_red_ratio is None else "glare_masked_red_ratio"

    (out_dir / "qc_report.json").write_text(json.dumps(qc_report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "resolved_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    feats["timeseries_20hz"].to_csv(out_dir / "timeseries_20hz.csv", index=False)
    feats["window_summary"].to_csv(out_dir / "window_summary.csv", index=False)

    # Diagnostic four-panel plot
    ts = feats["timeseries_20hz"]
    spatial_unit = "mm" if ts["norm_unit"].iloc[0] == "mm" else "shaft widths"
    fig, axes = plt.subplots(4, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(ts["timestamp_sec"], ts["left_speed_norm_s"], label="Analysis slot A")
    axes[0].plot(ts["timestamp_sec"], ts["right_speed_norm_s"], label="Analysis slot B")
    axes[0].set_ylabel(f"Speed ({spatial_unit}/s)")
    axes[0].set_title("NeuroSurgQuant | Image-space motion, redness and scope flags")
    axes[0].legend(loc="upper right")

    axes[1].plot(ts["timestamp_sec"], ts["inter_tool_tip_dist_norm"], color="teal")
    axes[1].set_ylabel(f"Tip distance ({spatial_unit})")

    axes[2].plot(ts["timestamp_sec"], ts["redness_proxy"], color="crimson")
    axes[2].set_ylabel("Redness (fraction)")
    axes[2].set_ylim(-0.05, 1.05)

    axes[3].step(ts["timestamp_sec"], ts["scope_reposition"], where="post", color="navy")
    axes[3].set_ylabel("Scope Shift")
    axes[3].set_yticks([0, 1])
    axes[3].set_ylim(-0.1, 1.1)
    axes[3].set_xlabel("Time (s)")

    plt.tight_layout()
    fig.savefig(out_dir / "summary_plot.png", dpi=150)
    plt.close(fig)
    return qc_report


def run_pipeline(
    video_path: Path,
    out_dir: Path,
    cfg: dict,
    yolo_weights: str | None = None,
) -> dict:
    """Process a video and replace the run artifacts after all steps succeed."""
    required_sections = {"qc", "video", "motion_compensation", "tracking", "features"}
    if not isinstance(cfg, dict) or any(not isinstance(cfg.get(key), dict) for key in required_sections):
        raise ValueError("Config must define qc, video, motion_compensation, tracking and features mappings.")
    resolved = deepcopy(cfg)
    if yolo_weights:
        resolved["tracking"]["yolo_weights_path"] = yolo_weights
    out_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".neurosurgquant-", dir=out_dir) as temporary:
        working = Path(temporary)
        report = _write_run(video_path, working, resolved)
        for artifact in working.iterdir():
            artifact.replace(out_dir / artifact.name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run NeuroSurgQuant pipeline.")
    parser.add_argument("--version", action="version", version=f"NeuroSurgQuant {__version__}")
    parser.add_argument("--video", type=Path, required=True, help="Path to input MP4 video.")
    parser.add_argument("--out", type=Path, default=Path("outputs/demo_run"), help="Output directory.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/default.yaml")
    parser.add_argument("--yolo-weights", type=str, default=None, help="Optional fine-tuned YOLOv11-seg .pt path.")
    args = parser.parse_args()

    try:
        cfg_data = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
        run_pipeline(args.video, args.out, cfg_data, yolo_weights=args.yolo_weights)
    except (OSError, ValueError, KeyError, ImportError, RuntimeError, yaml.YAMLError) as exc:
        parser.exit(1, f"NeuroSurgQuant: {exc}\n")
    print(f"NeuroSurgQuant pipeline complete. Outputs saved to {args.out}")
