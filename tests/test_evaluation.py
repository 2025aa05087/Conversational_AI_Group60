import unittest

from evaluation.run_scenarios import synthetic_records
from evaluation.run_retrieval import summarize


class SyntheticScenarioDataTests(unittest.TestCase):
    def test_synthetic_filter_excludes_other_records_and_rejects_other_files(self):
        records = [
            {"id": "ZON-DEMO-001", "name": "Demo"},
            {"id": "ZON-123", "name": "User record"},
        ]
        self.assertEqual(
            synthetic_records("zones.json", lambda _: records),
            [records[0]],
        )
        with self.assertRaises(ValueError):
            synthetic_records("inspections.json", lambda _: records)

    def test_retrieval_metrics_count_abstentions_false_accepts_and_raw_leaks(self):
        metrics = summarize([
            {"returned_ids": ["right"], "relevant_ids": ["right"],
             "raw_cross_building_results": 0, "raw_results": 1},
            {"returned_ids": [], "relevant_ids": ["missing"],
             "raw_cross_building_results": 1, "raw_results": 1},
            {"returned_ids": ["irrelevant"], "relevant_ids": [],
             "raw_cross_building_results": 0, "raw_results": 1},
        ])
        self.assertEqual(metrics["precision_at_1"], 0.5)
        self.assertEqual(metrics["positive_queries_with_hit"], 1)
        self.assertEqual(metrics["negative_false_accepts"], 1)
        self.assertEqual(metrics["raw_cross_building_results"], 1)


if __name__ == "__main__":
    unittest.main()
