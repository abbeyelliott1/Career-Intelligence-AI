import unittest
from unittest.mock import Mock

import numpy as np

from career_intelligence.rag.evidence import (
    build_occupation_evidence
)

from career_intelligence.rag.evidence_retriever import (
    retrieve_evidence,
    normalize_embeddings
)


class TestRAGRetrieval(unittest.TestCase):

    def setUp(self):

        self.evidence = build_occupation_evidence({
            "occupation_code": "15-2051.00",
            "title": "Data Scientists",
            "key_tasks": "Analyze data",
            "key_technologies": "Python; SQL",
            "median_annual_wage": 120230
        })

    def mock_encoder(self, documents):

        # Synthetic vectors for deterministic tests.
        # The question is most similar to technology.

        return np.array([
            [1.0, 0.0],  # Question
            [0.5, 0.5],  # Tasks
            [1.0, 0.0],  # Technology
            [0.0, 1.0]   # Labor market
        ])

    def test_retrieval_ranking(self):

        results = retrieve_evidence(
            "What technologies should I learn?",
            self.evidence,
            self.mock_encoder
        )

        self.assertEqual(
            results[0].evidence.topic,
            "technology"
        )

    def test_top_k(self):

        results = retrieve_evidence(
            "What technologies should I learn?",
            self.evidence,
            self.mock_encoder,
            top_k=2
        )

        self.assertEqual(len(results), 2)

    def test_rank_numbering(self):

        results = retrieve_evidence(
            "What technologies should I learn?",
            self.evidence,
            self.mock_encoder
        )

        self.assertEqual(
            [result.rank for result in results],
            [1, 2, 3]
        )

    def test_empty_question(self):

        with self.assertRaises(ValueError):

            retrieve_evidence(
                " ",
                self.evidence,
                self.mock_encoder
            )

    def test_empty_evidence(self):

        encoder = Mock()

        results = retrieve_evidence(
            "What should I learn?",
            [],
            encoder
        )

        self.assertEqual(results, [])

        encoder.assert_not_called()

    def test_vector_normalization(self):

        vectors = normalize_embeddings([
            [3.0, 4.0],
            [0.0, 2.0]
        ])

        np.testing.assert_allclose(
            np.linalg.norm(vectors, axis=1),
            [1.0, 1.0]
        )

    def test_invalid_vectors(self):

        with self.assertRaises(ValueError):

            normalize_embeddings([
                [float("nan"), 1.0]
            ])

    def test_zero_vector(self):

        with self.assertRaises(ValueError):

            normalize_embeddings([
                [0.0, 0.0]
            ])

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            retrieve_evidence(
                "What should I learn?",
                self.evidence,
                self.mock_encoder,
                top_k=0
            )

    def test_serialization(self):

        results = retrieve_evidence(
            "What technologies should I learn?",
            self.evidence,
            self.mock_encoder
        )

        result = results[0].to_dict()

        self.assertIn("evidence_id", result)
        self.assertIn("source", result)
        self.assertIn("similarity", result)
        self.assertIn("rank", result)

    def test_embedding_count_validation(self):

        def invalid_encoder(documents):

            return np.array([
                [1.0, 0.0]
            ])

        with self.assertRaises(ValueError):

            retrieve_evidence(
                "What should I learn?",
                self.evidence,
                invalid_encoder
            )


if __name__ == "__main__":

    unittest.main()