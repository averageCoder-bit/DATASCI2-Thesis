"""Synthetic checks for Phase6 ingestion analysis (no market data required)."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.experiments.phase6.ingestion_audit import (
    detect_csv_header, read_raw, recreate_original_transform, bad_window_count,
    compare_recreation, split_and_window_audit,
)

class Phase6IngestionContracts(unittest.TestCase):
    def test_detects_headerless_csv_and_keeps_first_row(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'raw.csv'
            path.write_text('2020-01-01 00:00:00,100,101,99,100,9\n'
                            '2020-01-01 00:05:00,101,102,100,101,8\n',encoding='utf8')
            probe=detect_csv_header(path)
            self.assertEqual(probe['first_row_kind'],'data')
            self.assertTrue(probe['legacy_default_read_csv_discards_first_observation'])
            self.assertEqual(len(read_raw(path,'data')),2)

    def test_detects_real_header_without_dropping_data(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'raw.csv'
            path.write_text('Date,Open,High,Low,Close,Volume\n'
                            '2020-01-01 00:00:00,100,101,99,100,9\n',encoding='utf8')
            probe=detect_csv_header(path)
            self.assertEqual(probe['first_row_kind'],'header')
            self.assertFalse(probe['legacy_default_read_csv_discards_first_observation'])
            self.assertEqual(len(read_raw(path,'header')),1)

    def test_windows_reject_a_nonfive_minute_step(self):
        dates=pd.date_range('2021-01-01',periods=61,freq='5min').to_series(index=None).reset_index(drop=True)
        count,bad=bad_window_count(dates,length=60)
        self.assertEqual((count,bad),(2,0))
        dates.iloc[29]=dates.iloc[28]+pd.Timedelta(minutes=4)
        count,bad=bad_window_count(dates,length=60)
        self.assertEqual((count,bad),(2,2))

    def test_original_transform_after_missing_first_row_shift(self):
        n=70
        dates=pd.date_range('2020-01-01',periods=n,freq='5min')
        close=100+np.cumsum(np.sin(np.arange(n)/7)*.1+.02)
        raw=pd.DataFrame({'Date':dates,'Open':close,'High':close+.1,
                          'Low':close-.1,'Close':close,'Volume':[1]*n})
        whole=recreate_original_transform(raw)
        legacy=recreate_original_transform(raw.iloc[1:].reset_index(drop=True))
        self.assertEqual(len(whole),len(legacy)+1)
        comp=compare_recreation(legacy,legacy)
        self.assertEqual(comp['recreated_only_timestamps'],0)
        self.assertEqual(comp['log_return_n_mismatch_at_1e-9'],0)

    def test_split_windows_match_expected_no_gaps(self):
        n=200
        dates=pd.date_range('2020-01-01',periods=n,freq='5min')
        df=pd.DataFrame({'Date':dates,'segment_id':[0]*n})
        rows=split_and_window_audit(df)
        self.assertEqual([r['rows'] for r in rows],[140,30,30])
        self.assertEqual([r['windows_according_to_original_sequence_py'] for r in rows],[81,0,0])
        self.assertEqual(sum(r['windows_with_at_least_one_non_5min_step'] for r in rows),0)

if __name__=='__main__':
    unittest.main()
