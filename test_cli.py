"""CLI acceptance and regression tests with synthetic input only."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from cli import evaluate_files
from make_example import make_example

CLI = Path(__file__).with_name("cli.py")


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.predictions, self.manifest = make_example(self.root / "fixture")
        self.output = self.root / "report.json"

    def update_manifest(self, **changes):
        obj = json.loads(self.manifest.read_text())
        obj.update(changes)
        self.manifest.write_text(json.dumps(obj))

    def replace_arrays(self, **changes):
        with np.load(self.predictions, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays.update(changes)
        np.savez(self.predictions, **arrays)
        self.update_manifest(prediction_sha256=hashlib.sha256(self.predictions.read_bytes()).hexdigest())

    def run_cli(self):
        return subprocess.run(
            [sys.executable, str(CLI), "--predictions", str(self.predictions),
             "--manifest", str(self.manifest), "--output", str(self.output)],
            capture_output=True, text=True, check=False,
        )

    def assert_invalid(self, message):
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)
        self.assertFalse(self.output.exists())

    def test_end_to_end_known_metrics(self):
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(self.output.read_text())
        metrics = report["metrics"]
        self.assertAlmostEqual(metrics["macro_auroc"], 0.75)
        self.assertAlmostEqual(metrics["macro_average_precision"], (5 / 6 + 1) / 2)
        self.assertEqual(metrics["n_valid_auroc_labels"], 1)
        self.assertEqual(metrics["n_valid_ap_labels"], 2)
        self.assertIsNone(metrics["per_label"][1]["average_precision"])
        self.assertTrue(report["integrity"]["checksum_verified"])
        self.assertEqual(report["provenance"]["data_kind"], "synthetic")
        self.assertIn("scikit-learn", report["software"])
        self.assertNotIn("sample_ids", report)

    def test_deterministic_report(self):
        first = evaluate_files(self.predictions, self.manifest)
        second = evaluate_files(self.predictions, self.manifest)
        self.assertEqual(first, second)

    def test_checksum_mismatch(self):
        self.update_manifest(prediction_sha256="0" * 64)
        self.assert_invalid("checksum mismatch")

    def test_missing_manifest_metadata(self):
        data = json.loads(self.manifest.read_text())
        del data["model_id"]
        self.manifest.write_text(json.dumps(data))
        self.assert_invalid("missing manifest fields")

    def test_public_data_requires_license(self):
        self.update_manifest(data_kind="public")
        self.assert_invalid("requires dataset_license")

    def test_duplicate_json_key(self):
        self.manifest.write_text('{"schema_version":1,"schema_version":1}')
        self.assert_invalid("duplicate JSON key")

    def test_duplicate_ids(self):
        self.replace_arrays(sample_ids=np.array(["a", "a", "b", "c"]))
        self.assert_invalid("sample_ids must be unique")

    def test_duplicate_label_names(self):
        self.replace_arrays(label_names=np.array(["a", "a", "b"]))
        self.assert_invalid("label_names must be unique")

    def test_invalid_scores(self):
        self.replace_arrays(y_score=np.full((4, 3), 1.1))
        self.assert_invalid("probabilities within")

    def test_logits_declaration_rejected(self):
        self.update_manifest(score_type="logits")
        self.assert_invalid("logits are not accepted")

    def test_invalid_ground_truth(self):
        self.replace_arrays(y_true=np.full((4, 3), 2))
        self.assert_invalid("binary 0/1")

    def test_bad_shape(self):
        self.replace_arrays(y_true=np.zeros((3, 3)))
        self.assert_invalid("identical shapes")

    def test_object_array_rejected_without_pickle(self):
        self.replace_arrays(sample_ids=np.array(["a", "b", "c", "d"], dtype=object))
        self.assert_invalid("allow_pickle=False")

    def test_malformed_archive_with_matching_checksum(self):
        self.predictions.write_bytes(b"not a zip")
        self.update_manifest(prediction_sha256=hashlib.sha256(self.predictions.read_bytes()).hexdigest())
        self.assert_invalid("invalid or unsupported NPZ")

    def test_missing_npz_member(self):
        np.savez(self.predictions, y_true=np.zeros((4, 3)))
        self.update_manifest(prediction_sha256=hashlib.sha256(self.predictions.read_bytes()).hexdigest())
        self.assert_invalid("NPZ must contain exactly")

    def test_non_array_archive_member(self):
        with zipfile.ZipFile(self.predictions, "w") as archive:
            for key in ("y_true", "y_score", "label_names", "sample_ids"):
                archive.writestr(key + ".npy", b"not an array")
        self.update_manifest(prediction_sha256=hashlib.sha256(self.predictions.read_bytes()).hexdigest())
        self.assert_invalid("NPZ members must be NumPy arrays")

    def test_invalid_json(self):
        self.manifest.write_text("{not JSON")
        self.assert_invalid("valid UTF-8 JSON")

    def test_existing_output_not_overwritten(self):
        self.output.write_text("keep this")
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.output.read_text(), "keep this")

    def test_input_not_overwritten(self):
        before = self.predictions.read_bytes()
        self.output = self.predictions
        result = self.run_cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(self.predictions.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
