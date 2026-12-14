"""Comprehensive unit tests."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import (
    _dimensionless_jerk,
    compute_lab_redness_proxy,
    extract_frame_and_window_features,
    kalman_rts_smooth_2d,
)
from src.instrument_track import (
    TemporalTipAssociator,
    ToolDetection,
    localize_tip_skeleton_and_obb,
)
from src.motion_comp import (
    MicroscopeMotionCompensator,
    compensate_point,
)
from src.qc_preprocess import (
    detect_specular_glare_mask,
    preprocess_frame,
)
from src.splits import make_group_disjoint_kfolds, make_group_disjoint_split
from src.workflow_models import (
    evaluate_workflow_predictions,
)


class TestNeuroSurgQuant(unittest.TestCase):
    def test_case_group_disjoint_split(self):
        df = pd.DataFrame(
            {
                "case_id": ["c1", "c1", "c2", "c2", "c3", "c4", "c5"],
                "surgeon_id": ["s1", "s1", "s2", "s2", "s1", "s3", "s2"],
                "frame": [1, 2, 1, 2, 1, 1, 1],
            }
        )
        tr, va = make_group_disjoint_split(df, group_col="case_id", val_fraction=0.4, seed=7)
        self.assertTrue(set(tr["case_id"]).isdisjoint(set(va["case_id"])))

    def test_surgeon_group_disjoint_split_and_kfolds(self):
        df = pd.DataFrame(
            {
                "case_id": [f"c{i}" for i in range(10)],
                "surgeon_id": [f"s{i // 2}" for i in range(10)],
            }
        )
        folds = make_group_disjoint_kfolds(df, group_col="surgeon_id", n_splits=5, seed=7)
        self.assertEqual(len(folds), 5)
        for tr, va in folds:
            self.assertTrue(set(tr["surgeon_id"]).isdisjoint(set(va["surgeon_id"])))

    def test_glare_mask_and_clahe(self):
        frame = np.full((120, 120, 3), (120, 130, 190), dtype=np.uint8)
        cv2.circle(frame, (60, 60), 8, (255, 255, 255), -1)
        fov = np.full((120, 120), 255, dtype=np.uint8)

        glare = detect_specular_glare_mask(frame, fov)
        self.assertGreater(np.count_nonzero(glare), 100)

        proc, gmask = preprocess_frame(frame, fov, apply_clahe=True, inpaint_glare=True)
        self.assertEqual(proc.shape, frame.shape)
        self.assertGreater(np.count_nonzero(gmask), 100)

    def test_redness_proxy_excludes_glare_and_out_of_view(self):
        fov = np.full((120, 120), 255, dtype=np.uint8)
        clean = np.full((120, 120, 3), (130, 140, 200), dtype=np.uint8)
        red_patch = clean.copy()
        cv2.circle(red_patch, (60, 60), 25, (15, 15, 200), -1)
        glare = np.zeros_like(fov)
        self.assertAlmostEqual(compute_lab_redness_proxy(clean, fov, glare), 0.0, places=3)
        self.assertGreater(compute_lab_redness_proxy(red_patch, fov, glare), 0.08)
        cv2.circle(glare, (60, 60), 27, 255, -1)
        self.assertAlmostEqual(compute_lab_redness_proxy(red_patch, fov, glare), 0.0, places=3)
        self.assertTrue(np.isnan(compute_lab_redness_proxy(red_patch, np.zeros_like(fov), glare)))

    def test_skeleton_tip_localization_and_shaft_width(self):
        fov = np.zeros((200, 200), dtype=np.uint8)
        cv2.circle(fov, (100, 100), 95, 255, -1)
        inst = np.zeros((200, 200), dtype=np.uint8)
        # Instrument entering from bottom-left (20, 180) with tip at (110, 95)
        cv2.line(inst, (20, 180), (110, 95), 255, thickness=16)
        tip, _, orient, shaft_w, _ = localize_tip_skeleton_and_obb(inst, fov)
        self.assertLess(np.hypot(tip[0] - 110.0, tip[1] - 95.0), 15.0)
        self.assertGreater(shaft_w, 10.0)
        self.assertLess(shaft_w, 26.0)

    def test_association_preserves_id_across_midline_crossing(self):
        assoc = TemporalTipAssociator()
        # Frame 0: Tool A at x=280, Tool B at x=360
        d0 = [
            ToolDetection(0, "suction", 280.0, 200.0, 220.0, 240.0, 900.0, confidence=0.9, bbox_xyxy=(200, 190, 290, 260)),
            ToolDetection(1, "bipolar", 360.0, 200.0, 420.0, 240.0, 900.0, confidence=0.9, bbox_xyxy=(350, 190, 440, 260)),
        ]
        out0 = assoc.update(d0)
        id_map0 = {d.label: d.track_id for d in out0}

        # Step Tool A smoothly across midline (x=320 -> x=350) while Tool B moves slightly right
        for step_x in (305.0, 330.0, 350.0):
            dt = [
                ToolDetection(0, "suction", step_x, 200.0, step_x - 60, 240.0, 900.0, confidence=0.9, bbox_xyxy=(step_x - 80, 190, step_x + 10, 260)),
                ToolDetection(1, "bipolar", 390.0, 205.0, 450.0, 245.0, 900.0, confidence=0.9, bbox_xyxy=(380, 195, 470, 265)),
            ]
            out_t = assoc.update(dt)
        id_map_end = {d.label: d.track_id for d in out_t}
        self.assertEqual(id_map0["suction"], id_map_end["suction"])
        self.assertEqual(id_map0["bipolar"], id_map_end["bipolar"])

    def test_motion_recovers_translation_and_starts_new_segment_on_lost_fit(self):
        rng = np.random.default_rng(42)
        image = rng.integers(30, 200, (160, 180, 3), dtype=np.uint8)
        mask = np.full(image.shape[:2], 255, dtype=np.uint8)
        motion = MicroscopeMotionCompensator()
        motion.step(image, mask)
        shift = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -4.0]])
        moved = cv2.warpAffine(image, shift, (image.shape[1], image.shape[0]))
        estimate, world = motion.step(moved, mask)
        self.assertTrue(estimate.is_valid)
        np.testing.assert_allclose(compensate_point((105.0, 96.0), world), (100.0, 100.0), atol=0.25)

        estimate, world = motion.step(np.zeros_like(image), mask)
        self.assertFalse(estimate.is_valid)
        np.testing.assert_allclose(world, np.eye(3))

    def test_feature_extraction_masks_gaps_and_keeps_window_fields(self):
        t = np.linspace(0, 8.0, 201)
        present = np.ones_like(t, dtype=int)
        # Create a 2.0-second missing-detection gap (t=3..5s)
        present[(t >= 3.0) & (t <= 5.0)] = 0
        df = pd.DataFrame(
            {
                "timestamp_sec": t,
                "left_present": present,
                "left_mc_x": 200 + 20 * np.sin(t),
                "left_mc_y": 200 + 15 * np.cos(t),
                "left_shaft_width_px": np.full_like(t, 32.0),
                "right_present": np.ones_like(t, dtype=int),
                "right_mc_x": 350 + 12 * np.cos(t),
                "right_mc_y": 220 + 14 * np.sin(t),
                "right_shaft_width_px": np.full_like(t, 32.0),
                "bleed_proxy": np.zeros_like(t),
                "scope_reposition": np.zeros_like(t, dtype=int),
            }
        )
        out = extract_frame_and_window_features(df, fps=25.0, smoother="kalman_rts")
        ts = out["timeseries_20hz"]
        ws = out["window_summary"]
        # Gap should remain masked (left_present == 0 inside t=3.2..4.8s)
        gap_slice = ts[(ts["timestamp_sec"] >= 3.2) & (ts["timestamp_sec"] <= 4.8)]
        self.assertTrue((gap_slice["left_present"] == 0).all())
        self.assertTrue((gap_slice["left_speed_px_s"].isna()).all())
        # Verify window summary fields
        for col in [
            "left_path_length_norm",
            "left_norm_angular_disp_rad_per_px",
            "mean_inter_tool_tip_dist_norm",
            "idle_time_frac",
            "microscope_adj_count",
        ]:
            self.assertIn(col, ws.columns)

    def test_identity_change_does_not_add_path_length(self):
        ts = np.arange(60) / 20
        first = ts < 1.5
        raw = pd.DataFrame({
            "timestamp_sec": ts,
            "left_present": 1,
            "left_track_id": np.where(first, 1, 2),
            "left_mc_x": np.where(first, 10.0, 1000.0),
            "left_mc_y": 0.0,
            "right_present": 0,
            "right_mc_x": 0.0,
            "right_mc_y": 0.0,
            "redness_proxy": 0.0,
            "scope_reposition": 0,
        })
        result = extract_frame_and_window_features(raw, fps=20)
        np.testing.assert_allclose(result["window_summary"]["left_path_length_px"], 0, atol=1e-8)
        self.assertTrue(result["timeseries_20hz"]["inter_tool_tip_dist_px"].isna().all())
        self.assertEqual(result["timeseries_20hz"]["left_trajectory_id"].nunique(), 2)

    def test_dimensionless_jerk_invariant_to_space_and_time_scaling(self):
        t = np.linspace(0.0, 2.0, 101)
        dt = t[1] - t[0]
        vx, vy = 3.0 * t**2, t**3
        reference = _dimensionless_jerk(vx, vy, dt)
        self.assertLess(reference, 0.0)
        for space_scale, time_scale in [(3.0, 1.0), (1.0, 2.5)]:
            velocity_scale = space_scale / time_scale
            scaled = _dimensionless_jerk(vx * velocity_scale, vy * velocity_scale, dt * time_scale)
            self.assertAlmostEqual(scaled, reference, places=9)

    def test_tsf_improves_edit_score_on_noisy_predictions(self):
        # True sequence: 40 frames of step 0, 40 frames of step 1, 40 frames of step 2
        y_true = np.array([0] * 40 + [1] * 40 + [2] * 40)
        probs = np.full((120, 3), 0.1, dtype=np.float64)
        for i, c in enumerate(y_true):
            probs[i, c] = 0.8
        # Inject isolated single-frame flicker spikes
        for spike_idx in (10, 25, 55, 70, 95):
            probs[spike_idx] = [0.05, 0.05, 0.9] if y_true[spike_idx] != 2 else [0.9, 0.05, 0.05]

        metrics = evaluate_workflow_predictions(y_true, probs, num_classes=3, tsf_mode="harmonic")
        self.assertGreater(metrics["tsf_edit_score"], metrics["raw_edit_score"])
        self.assertGreaterEqual(metrics["tsf_macro_f1"], metrics["raw_macro_f1"])


if __name__ == "__main__":
    unittest.main()
