"""Contract tests for five-seed comparison helpers (small synthetic fixtures)."""
import unittest
import numpy as np
from src.experiments.phase6.compare_lstm_median import aggregate, score_array, METRICS
from pathlib import Path
from tempfile import TemporaryDirectory

class FiveSeedComparisonTests(unittest.TestCase):
    def test_aggregate_uses_sample_standard_deviation(self):
        rows=[{key:float(i) for key in METRICS} for i in [1,2,3,4,5]]
        result=aggregate(rows)
        self.assertEqual(result['roc_auc']['mean'],3.0)
        self.assertAlmostEqual(result['roc_auc']['sample_sd'],np.sqrt(2.5))
    def test_single_seed_rejected(self):
        with self.assertRaises(ValueError):
            aggregate([{key:1.0 for key in METRICS}])
    def test_score_array_rejects_nonfinite_and_misaligned(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'v.npy'
            np.save(p,np.array([1.0,np.nan]))
            with self.assertRaises(ValueError): score_array(p,2)
            np.save(p,np.array([1.0,2.0]))
            with self.assertRaises(ValueError): score_array(p,3)
            self.assertEqual(score_array(p,2).tolist(),[1.0,2.0])
    def test_score_array_rejects_negative_mae(self):
        with TemporaryDirectory() as d:
            p=Path(d)/'v.npy'
            np.save(p,np.array([1.0,-1.0]))
            with self.assertRaises(ValueError): score_array(p,2)
if __name__=='__main__': unittest.main()
