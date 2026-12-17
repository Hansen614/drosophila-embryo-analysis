"""Regression checks on the reference movie and independent synthetic cases."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from embryo import spatial, morphology
from embryo.pipeline import assign_spindles

EXAMPLE = Path(__file__).resolve().parents[1] / "example"


class AnalysisTests(unittest.TestCase):
    def test_known_lag_and_direction(self):
        a = np.zeros(30)
        a[[5, 11, 20]] = 1
        b = np.roll(a, 2)
        for low, high, expected, side in [
            (a, b, -2, "low-projection"),
            (b, a, 2, "high-projection"),
            (a, a, 0, "neither"),
        ]:
            lag, corr = spatial.xcorr(low, high)
            self.assertEqual(lag, expected)
            self.assertEqual(spatial.leading_side(lag), side)
            self.assertAlmostEqual(corr, 1.0)

    def test_undirected_axes(self):
        values = spatial.acute_angles(np.radians([0, 90, 165, 180]), 0)
        np.testing.assert_allclose(values, [0, 90, 15, 0])

    def test_max_overlap_and_background(self):
        cells = np.array([[2, 2, 1, 0]])
        spindles = np.array([[1, 1, 1, 2]])
        records = [{"spindle_id": 1}, {"spindle_id": 2}]
        self.assertEqual(assign_spindles(cells, spindles, records), {2: 1})
        self.assertEqual([r["cell_label"] for r in records], [2, 0])

    def test_reference_keys(self):
        cells = pd.read_csv(EXAMPLE / "cell_features.csv.gz")
        sp = pd.read_csv(EXAMPLE / "spindle_detections.csv.gz")
        self.assertEqual((len(cells), cells.track_id.nunique(), len(sp)), (28913, 2769, 1245))
        self.assertFalse(cells.duplicated(["frame", "label"]).any())
        self.assertFalse(sp.duplicated(["frame", "spindle_id"]).any())
        self.assertEqual(cells.n_spindles.sum(), (sp.cell_label > 0).sum())

    def test_analysis_from_tables(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            spatial.run(EXAMPLE, out)
            morphology.run(EXAMPLE, out)
            rep = json.loads((out / "spatial.json").read_text())
            self.assertEqual(rep["QA_wave"]["best_axis_deg"], 55)
            self.assertEqual(rep["QA_wave"]["lag_frames"], -2)
            self.assertAlmostEqual(rep["QB_hertwig"]["mean_angle_deg"], 36.864645, places=5)
            stats = json.loads((out / "part2_report.json").read_text())
            self.assertEqual(stats["Q1_predivision"]["n_events"], 645)
            self.assertEqual(len(list(out.glob("*.png"))), 5)
