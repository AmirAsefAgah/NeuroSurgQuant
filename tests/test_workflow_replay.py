from __future__ import annotations

import unittest

import numpy as np

from src.workflow_replay import (
    LEGACY_SLOTS,
    score_organizer_steps,
    score_repaired_steps,
    score_sequence,
)


class WorkflowReplayTests(unittest.TestCase):
    def test_fixed_legacy_slots_include_absent_classes(self):
        labels = np.array([14, 14, 1])
        scores = score_sequence(labels, labels, LEGACY_SLOTS)
        self.assertAlmostEqual(scores["macro_f1"], 2 / 15)
        self.assertEqual(scores["edit_score"], 100)
        self.assertEqual(scores["f1_50"], 100)

    def test_organizer_drops_only_reference_exclusions_and_collapses_afterwards(self):
        reference = np.array([1, -1, 1, 11, 12, 13, 14])
        prediction = np.array([1, 10, 1, 8, 11, 9, 14])
        scores = score_organizer_steps(reference, prediction)
        self.assertAlmostEqual(scores["organizer_macro_f1"], 0.5)
        self.assertAlmostEqual(scores["organizer_edit"], 2 / 3)
        self.assertAlmostEqual(scores["organizer_step_score"], (0.5 + 2 / 3) / 2)

    def test_repaired_dense_outputs_restore_nonconsecutive_step_ids(self):
        scores = score_repaired_steps(np.array([1, 11, 12, 14]), np.array([0, 0, 10, 11]))
        self.assertEqual(scores["n_scored_rows"], 3)
        self.assertAlmostEqual(scores["fixed_12_macro_f1"], 3 / 12)
        self.assertEqual(scores["organizer_step_score"], 1)
        with self.assertRaisesRegex(ValueError, "12 dense step IDs"):
            score_repaired_steps(np.array([12]), np.array([12]))

    def test_segment_scoring_cannot_reuse_a_reference_segment(self):
        scores = score_sequence(np.array([1, 1, 1, 1, 1]), np.array([1, 1, 2, 1, 1]), (1, 2))
        self.assertEqual(scores["f1_25"], 50)
        self.assertEqual(scores["f1_50"], 0)


if __name__ == "__main__":
    unittest.main()
