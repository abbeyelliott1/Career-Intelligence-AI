import unittest

import pandas as pd

from career_intelligence.retrieval.retrieval_evidence import (
    attach_retrieval_evidence,
    evidence_by_occupation
)


class TestRetrievalEvidence(unittest.TestCase):

    def setUp(self):

        self.hybrid = pd.DataFrame([
            {
                "ONET_SOC_Code": "15-2051.00",
                "TFIDF_Rank": 1,
                "Semantic_Rank": 1,
                "Hybrid_Score": 0.032
            },
            {
                "ONET_SOC_Code": "15-1252.00",
                "TFIDF_Rank": None,
                "Semantic_Rank": 2,
                "Hybrid_Score": 0.016
            }
        ])

        self.lexical = pd.DataFrame([
            {
                "ONET_SOC_Code": "15-2051.00",
                "Similarity": 0.2,
                "Matching_Terms": "python, SQL, python"
            }
        ])

        self.semantic = pd.DataFrame([
            {
                "ONET_SOC_Code": "15-2051.00",
                "Semantic_Score": 0.5,
                "Role": 0.6,
                "Tasks": 0.4,
                "Technology": float("nan")
            },
            {
                "ONET_SOC_Code": "15-1252.00",
                "Semantic_Score": 0.2,
                "Role": -0.1
            }
        ])

        self.results = attach_retrieval_evidence(
            self.hybrid,
            self.lexical,
            self.semantic
        )

        self.evidence = evidence_by_occupation(
            self.results
        )

    def test_original_ranking_preserved(self):

        pd.testing.assert_frame_equal(
            self.results.drop(
                columns="Retrieval_Evidence"
            ),
            self.hybrid
        )

    def test_matching_terms(self):

        self.assertEqual(
            self.evidence["15-2051.00"]["matching_terms"],
            ["python", "SQL"]
        )

    def test_missing_semantic_component(self):

        components = self.evidence[
            "15-2051.00"
        ]["semantic_components"]

        self.assertIsNone(components["technology"])

    def test_missing_lexical_result(self):

        result = self.evidence["15-1252.00"]

        self.assertIsNone(result["lexical_rank"])
        self.assertEqual(result["matching_terms"], [])

    def test_negative_semantic_similarity_preserved(self):

        components = self.evidence[
            "15-1252.00"
        ]["semantic_components"]

        self.assertEqual(components["role"], -0.1)

    def test_missing_evidence_lookup(self):

        self.assertEqual(
            evidence_by_occupation(self.hybrid),
            {}
        )

    def test_empty_results(self):

        result = attach_retrieval_evidence(
            self.hybrid.iloc[:0],
            pd.DataFrame(),
            pd.DataFrame()
        )

        self.assertTrue(result.empty)


if __name__ == "__main__":
    unittest.main()