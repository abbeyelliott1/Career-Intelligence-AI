import unittest
from pathlib import Path

import pandas as pd

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.retrieval.hybrid_matcher import (
    fuse_rankings
)

from career_intelligence.recommendations.career_readiness import (
    assess_education
)


class TestConfiguration(unittest.TestCase):

    def test_project_root(self):

        expected = Path(__file__).resolve().parents[1]

        self.assertEqual(
            PROJECT_ROOT.resolve(),
            expected
        )

    def test_data_directory_exists(self):

        self.assertTrue(
            (PROJECT_ROOT / "data").is_dir()
        )


class TestHybridRanking(unittest.TestCase):

    def setUp(self):

        self.tfidf = pd.DataFrame({
            "ONET_SOC_Code": ["A", "B"],
            "Title": ["Occupation A", "Occupation B"]
        })

        self.semantic = pd.DataFrame({
            "ONET_SOC_Code": ["B", "C"],
            "Title": ["Occupation B", "Occupation C"]
        })

    def test_shared_recommendation_ranks_first(self):

        results = fuse_rankings(
            self.tfidf,
            self.semantic,
            top_k=3
        )

        self.assertEqual(
            results.iloc[0]["ONET_SOC_Code"],
            "B"
        )

    def test_unique_recommendations(self):

        results = fuse_rankings(
            self.tfidf,
            self.semantic,
            top_k=3
        )

        self.assertTrue(
            results["ONET_SOC_Code"].is_unique
        )

    def test_top_k(self):

        results = fuse_rankings(
            self.tfidf,
            self.semantic,
            top_k=2
        )

        self.assertEqual(len(results), 2)


class TestEducationAlignment(unittest.TestCase):

    def test_matching_education(self):

        result = assess_education(
            "bachelors",
            "Bachelor's degree"
        )

        self.assertEqual(
            result,
            "At or above typical education level"
        )

    def test_below_typical_education(self):

        result = assess_education(
            "bachelors",
            "Master's degree"
        )

        self.assertEqual(
            result,
            "Below typical education level"
        )

    def test_missing_education(self):

        result = assess_education(
            "bachelors",
            pd.NA
        )

        self.assertEqual(
            result,
            "Occupational education data unavailable"
        )


if __name__ == "__main__":
    unittest.main()