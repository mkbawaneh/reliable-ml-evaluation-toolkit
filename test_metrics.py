"""Run with: python -m unittest -v"""

import unittest

import numpy as np

from metrics import evaluate_multilabel


class EvaluationTests(unittest.TestCase):
    def test_perfect_ranking_and_degenerate_labels(self):
        ground_truth = np.array([
            [0, 0, 1],
            [1, 0, 1],
            [0, 0, 1],
            [1, 0, 1],
        ])
        predictions = np.array([
            [0.1, 0.2, 0.7],
            [0.9, 0.1, 0.8],
            [0.3, 0.3, 0.6],
            [0.7, 0.4, 0.9],
        ])
        result = evaluate_multilabel(ground_truth, predictions, ["mixed", "all_negative", "all_positive"])
        self.assertAlmostEqual(result["macro_auroc"], 1.0)
        self.assertAlmostEqual(result["macro_average_precision"], 1.0)
        self.assertEqual(result["n_valid_auroc_labels"], 1)
        self.assertEqual(result["n_valid_ap_labels"], 2)
        self.assertIsNone(result["per_label"][1]["auroc"])
        self.assertIsNone(result["per_label"][1]["average_precision"])
        self.assertIsNone(result["per_label"][2]["auroc"])
        self.assertAlmostEqual(result["per_label"][2]["average_precision"], 1.0)

    def test_undefined_macro_is_none(self):
        result = evaluate_multilabel(np.zeros((3, 2)), np.full((3, 2), 0.4))
        self.assertIsNone(result["macro_auroc"])
        self.assertIsNone(result["macro_average_precision"])
        self.assertEqual(result["n_valid_auroc_labels"], 0)

    def test_invalid_data_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[1, 0]]), np.array([[0.9, np.nan]]))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[2, 0]]), np.array([[0.9, 0.1]]))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[1, 0]]), np.array([[1.2, 0.1]]))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[1, 0]]), np.array([[0.9]]))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[1, 0]]), np.array([[0.9, 0.1]]), ["only_one"])


    def test_known_imperfect_ranking_independent_expected_values(self):
        """2 positives; 3/4 positive-negative pairs ordered correctly.

        AUROC = 3/4; AP = (precision@1 + precision@3)/2 = 5/6.
        These expected numbers are computed manually, not by sklearn.
        """
        truth = np.array([[0], [0], [1], [1]])
        score = np.array([[0.1], [0.4], [0.35], [0.8]])
        result = evaluate_multilabel(truth, score)
        self.assertAlmostEqual(result["macro_auroc"], 0.75)
        self.assertAlmostEqual(result["macro_average_precision"], 5 / 6)
        self.assertEqual(result["n_valid_auroc_labels"], 1)
        self.assertEqual(result["n_valid_ap_labels"], 1)

    def test_equal_scores_are_not_perfect(self):
        truth = np.array([[0], [1], [0], [1]])
        score = np.full((4, 1), 0.5)
        result = evaluate_multilabel(truth, score)
        self.assertAlmostEqual(result["macro_auroc"], 0.5)
        self.assertAlmostEqual(result["macro_average_precision"], 0.5)

    def test_all_positive_class_handling(self):
        truth = np.ones((4, 1), dtype=int)
        score = np.array([[0.1], [0.3], [0.5], [0.9]])
        result = evaluate_multilabel(truth, score)
        self.assertIsNone(result["macro_auroc"])
        self.assertAlmostEqual(result["macro_average_precision"], 1.0)
        self.assertEqual(result["n_valid_auroc_labels"], 0)
        self.assertEqual(result["n_valid_ap_labels"], 1)

    def test_rejects_duplicate_names(self):
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[0, 1], [1, 0]]),
                                np.array([[0.1, 0.8], [0.8, 0.1]]),
                                ["same", "same"])

    def test_rejects_empty_arrays(self):
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.zeros((0, 2)), np.zeros((0, 2)))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.zeros((3, 0)), np.zeros((3, 0)))

    def test_rejects_nonfinite_ground_truth_and_infinite_scores(self):
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[0.0], [np.nan]]), np.array([[0.2], [0.7]]))
        with self.assertRaises(ValueError):
            evaluate_multilabel(np.array([[0], [1]]), np.array([[0.2], [np.inf]]))

    def test_prevalence_and_counts_agree(self):
        truth = np.array([[0, 1], [1, 1], [1, 0], [0, 0]])
        score = np.array([[0.3, 0.9], [0.7, 0.8], [0.8, 0.2], [0.2, 0.1]])
        report = evaluate_multilabel(truth, score, ["A", "B"])
        for row in report["per_label"]:
            self.assertEqual(row["positives"] + row["negatives"], report["n_samples"])
            self.assertEqual(row["prevalence"], row["positives"] / report["n_samples"])
        self.assertEqual(report["n_valid_auroc_labels"], 2)

    def test_demo_is_deterministic(self):
        import contextlib
        import io
        from demo import main
        first, second = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(first):
            main()
        with contextlib.redirect_stdout(second):
            main()
        self.assertEqual(first.getvalue(), second.getvalue())
        self.assertIn("SYNTHETIC DEMO ONLY", first.getvalue())


if __name__ == "__main__":
    unittest.main()
