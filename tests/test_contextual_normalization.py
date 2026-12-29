import unittest

import numpy as np
import pandas as pd

from career_intelligence.skills import skill_normalizer

from career_intelligence.skills.contextual_skill_normalizer import (
    rank_contextual_concepts,
    build_context_index
)


class TestContextualNormalization(unittest.TestCase):

    def setUp(self):

        self.catalog = pd.DataFrame({
            "Concept_ID": ["a", "b"],
            "Label": [
                "General competency",
                "Specialized competency"
            ],
            "Concept_Type": [
                "competency",
                "competency"
            ],
            "Feature_Type": [
                "skill",
                "knowledge"
            ]
        })

        self.embeddings = np.array([
            [0.80, 0.60],
            [0.78, np.sqrt(1 - 0.78 ** 2)]
        ])

        self.query_vector = np.array([1.0, 0.0])

        self.context_index = pd.DataFrame({
            "ONET_SOC_Code": [
                "29-1141.00",
                "29-1141.00"
            ],
            "Concept_ID": ["a", "b"],
            "Context_Importance": [2.0, 4.8],
            "Reference_Importance": [4.0, 2.8]
        })

    def test_context_changes_ranking(self):

        results = rank_contextual_concepts(
            "Professional experience",
            self.query_vector,
            self.catalog,
            self.embeddings,
            self.context_index,
            occupation_code="29-1141.00",
            top_k=2
        )

        self.assertEqual(
            results.iloc[0]["Concept_ID"],
            "b"
        )

    def test_missing_context_preserves_baseline(self):

        baseline = skill_normalizer.rank_concepts(
            "Professional experience",
            self.query_vector,
            self.catalog,
            self.embeddings,
            top_k=2
        )

        contextual = rank_contextual_concepts(
            "Professional experience",
            self.query_vector,
            self.catalog,
            self.embeddings,
            self.context_index,
            occupation_code=None,
            top_k=2
        )

        self.assertEqual(
            baseline["Concept_ID"].tolist(),
            contextual["Concept_ID"].tolist()
        )

    def test_exact_match_retains_priority(self):

        results = rank_contextual_concepts(
            "General competency",
            self.query_vector,
            self.catalog,
            self.embeddings,
            self.context_index,
            occupation_code="29-1141.00",
            top_k=2
        )

        self.assertEqual(
            results.iloc[0]["Concept_ID"],
            "a"
        )

    def test_zero_weight_preserves_ranking(self):

        results = rank_contextual_concepts(
            "Professional experience",
            self.query_vector,
            self.catalog,
            self.embeddings,
            self.context_index,
            occupation_code="29-1141.00",
            context_weight=0.0,
            top_k=2
        )

        self.assertEqual(
            results["Concept_ID"].tolist(),
            ["a", "b"]
        )

    def test_reference_excludes_current_occupation(self):

        requirements = pd.DataFrame({
            "ONET_SOC_Code": ["occupation_a", "occupation_b"],
            "Feature Type": ["skill", "skill"],
            "Element ID": ["1", "1"],
            "Importance": [5.0, 2.0]
        })

        index = build_context_index(requirements)

        result = index[
            index["ONET_SOC_Code"] == "occupation_a"
        ].iloc[0]

        self.assertEqual(
            result["Reference_Importance"],
            2.0
        )

    def test_invalid_context_weight(self):

        with self.assertRaises(ValueError):

            rank_contextual_concepts(
                "Professional experience",
                self.query_vector,
                self.catalog,
                self.embeddings,
                self.context_index,
                context_weight=1.5
            )


if __name__ == "__main__":
    unittest.main()