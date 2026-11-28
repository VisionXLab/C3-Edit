import copy
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
from metrics_statistics import build_statistics


class StatisticsTests(unittest.TestCase):
    def setUp(self):
        self.records = [
            {"id": 1, "mapping_id": "a", "difficulty_level": "easy",
             "parsed_output": {"edit_plan": [{}, {}]}},
            {"id": 2, "mapping_id": "b", "difficulty_level": "hard",
             "parsed_output": {"edit_plan": [{}] * 8}},
        ]
        self.rows = [
            dict(id=1, mapping_id="a", status="ok",
                 instruction_following_status="ok", instruction_following_yes=1,
                 instruction_following_total=2, instruction_following_score=0.5,
                 instruction_following_all_pass=False,
                 edit_consistency_status="ok", edit_consistency_score=3,
                 nonedit_status="ok", psnr=20, ssim=0.8),
            dict(id=2, mapping_id="b", status="partial",
                 instruction_following_status="ok", instruction_following_yes=8,
                 instruction_following_total=8, instruction_following_score=1,
                 instruction_following_all_pass=True,
                 edit_consistency_status="error", edit_consistency_score=None,
                 nonedit_status="no_nonedit_region", psnr=None, ssim=None),
        ]

    def report(self, rows=None):
        return build_statistics(self.rows if rows is None else rows,
                                self.records, Path("manifest.json"), Path("metrics.csv"))

    def test_macro_and_missing(self):
        report = self.report()
        overall = report["groups"]["Overall"]
        self.assertEqual(overall["means"]["ISR"], 0.75)
        self.assertEqual(overall["means"]["SIA"], 0.5)
        self.assertEqual(overall["means"]["TAP"], 3)
        self.assertEqual(overall["valid_counts"]["PSNR"], 1)
        self.assertIsNone(report["groups"]["Medium"]["means"]["ISR"])

    def test_paper_columns_match_historical_csv(self):
        current = copy.deepcopy(self.rows)
        for row in current:
            row["tap_score"] = row.pop("edit_consistency_score")
            row["tap_status"] = row.pop("edit_consistency_status")
            row["ntc_status"] = row.pop("nonedit_status")

        report = self.report(current)
        self.assertEqual(report, self.report(self.rows))
        self.assertEqual(list(report["groups"]), ["Easy", "Medium", "Hard", "Extreme", "Overall"])
        self.assertIn("TAP", report["groups"]["Easy"]["means"])

    def test_subset_and_empty(self):
        self.assertEqual(self.report(self.rows[:1])["evaluated_cases"], 1)
        self.assertEqual(self.report([])["groups"]["Overall"]["cases"], 0)

    def test_invalid_identity_counts_and_duplicates(self):
        for key, value in [("mapping_id", "wrong"),
                           ("instruction_following_total", 3),
                           ("instruction_following_all_pass", True)]:
            rows = copy.deepcopy(self.rows)
            rows[0][key] = value
            with self.assertRaises(ValueError):
                self.report(rows)
        with self.assertRaises(ValueError):
            self.report([self.rows[0], self.rows[0]])

    def test_infinity_and_nan(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["psnr"] = math.inf
        group = self.report(rows)["groups"]["Overall"]
        self.assertIsNone(group["means"]["PSNR"])
        self.assertEqual(group["valid_counts"]["PSNR"], 0)
        self.assertEqual(group["positive_infinite_counts"]["PSNR"], 1)
        rows[0]["psnr"] = math.nan
        with self.assertRaises(ValueError):
            self.report(rows)

    def test_finite_mean_excludes_infinity_but_keeps_ssim(self):
        rows = copy.deepcopy(self.rows)
        rows[0]["psnr"] = math.inf
        rows[1].update(nonedit_status="ok", psnr=30, ssim=0.6)
        overall = self.report(rows)["groups"]["Overall"]
        self.assertEqual(overall["means"]["PSNR"], 30)
        self.assertEqual(overall["valid_counts"]["PSNR"], 1)
        self.assertEqual(overall["positive_infinite_counts"]["PSNR"], 1)
        self.assertEqual(overall["valid_counts"]["SSIM"], 2)
        self.assertAlmostEqual(overall["means"]["SSIM"], 0.7)

    def test_disabled(self):
        rows = copy.deepcopy(self.rows)
        for row in rows:
            row["instruction_following_status"] = "disabled"
        self.assertEqual(self.report(rows)["groups"]["Overall"]["valid_counts"]["ISR"], 0)


if __name__ == "__main__":
    unittest.main()
