"""Fast, dependency-free regression tests for Phase 7 evidence collector.

Works with pytest (recommended) or python -m unittest.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from zipfile import ZipFile

SCRIPT = Path(__file__).resolve().parents[1] / "phase7_collect_evidence.py"
spec = importlib.util.spec_from_file_location("phase7_collect_evidence", SCRIPT)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class TestCollector(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "reproduction/phase6/phase6i_ba_threshold_f1_validation_01").mkdir(parents=True)
        (self.root / "reproduction/phase6/phase6i_ba_threshold_f1_validation_01/phase6i_summary.json").write_text(
            json.dumps({"phase":"6I", "protocol":"last_causal3", "threshold_selection":"maximize_validation_balanced_accuracy", "rows":75}),
            encoding="utf-8")
    def tearDown(self):
        self.tmp.cleanup()

    def test_csv_serialization(self):
        s = m.csv_text([{"phase": "6I", "n": 75}], ["phase", "n"])
        self.assertEqual(s.splitlines(), ["phase,n", "6I,75"])

    def test_sha256(self):
        p = self.root / "sample.md"; p.write_bytes(b"abc")
        self.assertEqual(m.sha256_file(p), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")

    def test_safe_file_excludes_env(self):
        p = self.root / ".env"; p.write_text("SECRET=X")
        self.assertFalse(m.safe_file(p, self.root))
        self.assertTrue(m.safe_file(self.root / "reproduction/phase6/phase6i_ba_threshold_f1_validation_01/phase6i_summary.json", self.root))

    def test_safe_file_excludes_secrets_dir(self):
        p = self.root / "secrets" / "summary.csv"
        p.parent.mkdir();p.write_text("foo")
        self.assertFalse(m.safe_file(p, self.root))

    def test_default_includes_reports_but_not_scores(self):
        class Args: include_labels=False;include_scores=False;include_checkpoints=False;include_prepared_tensors=False
        args=Args()
        p=Path("fold_01/seed_42.json")
        self.assertTrue(m.classify(p, "phase6g_gmm_25runs_01", args))
        self.assertFalse(m.classify(Path("fold_01/seed_42_scores.npz"), "phase6g_gmm_25runs_01",args))
        self.assertFalse(m.classify(Path("fold_01/labels/test_labels.csv"), "walkforward_prepared_01", args))
        self.assertFalse(m.classify(Path("fold_01/trainings/run_seed_42/seed_42/test_mae.npy"), "walkforward_runs_01",args))

    def test_opt_in_score_arrays(self):
        class Args: include_labels=True;include_scores=True;include_checkpoints=False;include_prepared_tensors=False
        args=Args()
        self.assertTrue(m.classify(Path("fold_01/seed_42_scores.npz"), "phase6g_gmm_25runs_01",args))
        self.assertTrue(m.classify(Path("fold_01/trainings/run_seed_42/seed_42/test_mae.npy"), "walkforward_runs_01",args))
        self.assertTrue(m.classify(Path("fold_01/labels/test_labels.csv"), "walkforward_prepared_01",args))
        self.assertFalse(m.classify(Path("fold_01/trainings/run_seed_42/seed_42/best.weights.h5"), "walkforward_runs_01",args))

    def test_missing_core_detected(self):
        checks=m.check_repo(self.root)
        self.assertTrue(any(not c["pass"] for c in checks))
        self.assertTrue(any(c["code"]=="phase6i_75_row_csv" and not c["pass"] for c in checks))

    def test_preflight_never_writes_output(self):
        out=self.root / "output.zip"
        status=m.main(["--repo-root",str(self.root),"--preflight","--out",str(out)])
        self.assertEqual(status,2)
        self.assertFalse(out.exists())

    def test_strict_run_refuses_missing_core(self):
        out=self.root / "output.zip"
        status=m.main(["--repo-root",str(self.root),"--run","--out",str(out)])
        self.assertEqual(status,2)
        self.assertFalse(out.exists())

    def test_partial_run_self_labels_and_no_overwrite(self):
        out=self.root / "partial.zip"
        argv=["--repo-root",str(self.root),"--run","--allow-partial","--out",str(out)]
        self.assertEqual(m.main(argv),0)
        with ZipFile(out) as z:
            manifest=json.loads(z.read("metadata/collection_manifest.json"))
            self.assertEqual(manifest["status"], "INCOMPLETE_PARTIAL_COLLECTION")
            self.assertTrue(any(x["repo_relative_path"].endswith("phase6i_summary.json") for x in manifest["files"]))
            self.assertIn("Required checks failed:", z.read("00_READ_ME_FIRST.md").decode())
        self.assertEqual(m.main(argv),2)

    def test_external_extra_rejected(self):
        # The collector must not let --extra escape the user-selected repo.
        with self.assertRaises(ValueError):
            m.main(["--repo-root",str(self.root),"--preflight", "--extra",str(self.root.parent / "unrelated.txt")])

    def test_chapter_map_mentions_threshold_rule(self):
        guide=m.integration_map()
        self.assertIn("validation BA",guide)
        self.assertIn("Chapter IV",guide)
        self.assertIn("last_causal3",guide)


if __name__ == "__main__":
    unittest.main()
