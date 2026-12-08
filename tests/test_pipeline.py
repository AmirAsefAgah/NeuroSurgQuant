"""Unit tests verifying zero-leakage splits and motion-compensated feature integrity."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.features import extract_frame_and_window_features
from src.motion_comp import compensate_point
from src.splits import make_group_disjoint_split


class TestNeuroSurgQuant(unittest.TestCase):
    def test_zero_leakage_split(self):
        df = pd.DataFrame(
            {
                "case_id": ["c1", "c1", "c2", "c2", "c3", "c4", "c5"],
                "surgeon_id": ["s1", "s1", "s2", "s2", "s1", "s3", "s2"],
                "frame": [1, 2, 1, 2, 1, 1, 1],
            }
        )
        tr, va = make_group_disjoint_split(df, group_col="case_id", val_fraction=0.4, seed=7)
        self.assertTrue(set(tr["case_id"]).isdisjoint(set(va["case_id"])))

    def test_motion_compensation_inverse(self):
        # If camera translated (+10, -5), inverse cum_affine translates (-10, +5)
        cum_affine = np.array([[1.0, 0.0, -10.0], [0.0, 1.0, 5.0], [0.0, 0.0, 1.0]])
        x, y = compensate_point((110.0, 95.0), cum_affine)
        self.assertAlmostEqual(x, 100.0)
        self.assertAlmostEqual(y, 100.0)

    def test_feature_extraction_no_nans(self):
        t = np.linspace(0, 6.0, 151)
        df = pd.DataFrame(
            {
                "timestamp_sec": t,
                "left_present": np.ones_like(t, dtype=int),
                "left_mc_x": 200 + 15 * np.sin(t),
                "left_mc_y": 200 + 10 * np.cos(t),
                "right_present": np.ones_like(t, dtype=int),
                "right_mc_x": 350 + 12 * np.cos(t),
                "right_mc_y": 220 + 14 * np.sin(t),
                "bleed_proxy": np.zeros_like(t),
                "scope_reposition": np.zeros_like(t, dtype=int),
            }
        )
        out = extract_frame_and_window_features(df, fps=25.0)
        self.assertFalse(out["timeseries_20hz"].isna().any().any())
        self.assertGreater(len(out["window_summary"]), 0)


if __name__ == "__main__":
    unittest.main()
