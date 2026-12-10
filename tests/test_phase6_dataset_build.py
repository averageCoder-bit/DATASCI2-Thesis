"""Phase 6A corrected dataset builder contract tests (no market data required)."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.phase6.build_corrected_dataset import (
    chronological_split, count_windows, save_sequences, check_audit,
)


def make_frame(n: int = 150, start: str = '2023-01-01 00:00:00') -> pd.DataFrame:
    d = pd.date_range(start, periods=n, freq='5min')
    data = {'Date': d, 'segment_id': [0]*n}
    for i, col in enumerate((
        'log_return','range_pct','body_pct','upper_wick_pct',
        'lower_wick_pct','rolling_volatility','rolling_mean_return'
    )):
        data[col] = np.arange(n, dtype=float) + i
    return pd.DataFrame(data)


class Phase6DatasetBuilder(unittest.TestCase):
    def test_windows_match_legacy_count_and_metadata(self):
        frame = make_frame(120)
        self.assertEqual(count_windows(frame), 61)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'X.npy'
            n, records = save_sequences(frame, path)
            self.assertEqual(n, 61)
            self.assertEqual(len(records), n)
            self.assertEqual(records[0]['sequence_id'], 0)
            self.assertEqual(records[-1]['sequence_id'], 60)
            x = np.load(path, allow_pickle=False)
            self.assertEqual(x.shape, (61, 60, 7))
            np.testing.assert_allclose(x[0, 0], np.arange(7, dtype=float))
            np.testing.assert_allclose(x[-1, -1], 119 + np.arange(7, dtype=float))

    def test_rejects_bad_timestamp_spacing(self):
        frame = make_frame(120)
        frame.loc[85, 'Date'] += pd.Timedelta(minutes=1)
        with self.assertRaisesRegex(ValueError, 'Non-five-minute'):
            count_windows(frame)

    def test_partition_boundary_not_shared(self):
        frame = make_frame(1000)
        s = chronological_split(frame)
        self.assertEqual([len(s[k]) for k in ('train','validation','test')], [700, 150, 150])
        self.assertLess(s['train'].Date.max(), s['validation'].Date.min())
        self.assertLess(s['validation'].Date.max(), s['test'].Date.min())
        self.assertEqual(count_windows(s['train']), 641)
        self.assertEqual(count_windows(s['validation']), 91)
        self.assertEqual(count_windows(s['test']), 91)

    def test_rejects_changed_source_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / 'raw.csv'
            archive = Path(temp) / 'archive.bin'
            raw.write_text('unchanged raw')
            archive.write_bytes(b'archive')
            report = {'purpose':'read_only_source_data_reconciliation',
                      'csv_probe':{'first_row_kind':'data'},
                      'raw_sha256':'not-real-hash'}
            with self.assertRaisesRegex(ValueError, 'differs'):
                check_audit(report, raw, archive)

    def test_rejects_no_train_sequences(self):
        frame = make_frame(55)
        self.assertEqual(count_windows(frame), 0)
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'no valid'):
                save_sequences(frame, Path(temp) / 'X.npy')


if __name__ == '__main__':
    unittest.main()
