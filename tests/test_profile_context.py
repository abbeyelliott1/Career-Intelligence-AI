import unittest

import numpy as np

from pydantic import ValidationError

from career_intelligence.skills.profile_context import (
    build_contextual_query,
    blend_query_embeddings,
    DEFAULT_CONTEXT_WEIGHT
)

from career_intelligence.api.schemas import (
    SkillNormalizationRequest
)


class TestProfileContext(unittest.TestCase):

    def setUp(self):

        self.activity_vectors = np.array(
            [[1.0, 0.0]],
            dtype=np.float32
        )

        self.context_vectors = np.array(
            [[0.0, 1.0]],
            dtype=np.float32
        )

    def test_contextual_query_contains_background(self):

        result = build_contextual_query(
            "develop pipelines",
            "Data engineer working with Python and SQL"
        )

        self.assertIn("develop pipelines", result)
        self.assertIn("Data engineer", result)

    def test_empty_background(self):

        result = build_contextual_query(
            "develop pipelines",
            ""
        )

        self.assertEqual(result, "develop pipelines")

    def test_zero_context_weight(self):

        result = blend_query_embeddings(
            self.activity_vectors,
            self.context_vectors,
            context_weight=0.0
        )

        np.testing.assert_allclose(
            result,
            self.activity_vectors,
            atol=1e-6
        )

    def test_full_context_weight(self):

        result = blend_query_embeddings(
            self.activity_vectors,
            self.context_vectors,
            context_weight=1.0
        )

        np.testing.assert_allclose(
            result,
            self.context_vectors,
            atol=1e-6
        )

    def test_normalized_embedding(self):

        result = blend_query_embeddings(
            self.activity_vectors,
            self.context_vectors
        )

        norms = np.linalg.norm(result, axis=1)

        np.testing.assert_allclose(
            norms,
            np.ones(len(result)),
            atol=1e-6
        )

    def test_selected_context_weight(self):

        self.assertAlmostEqual(
            DEFAULT_CONTEXT_WEIGHT,
            0.65
        )


class TestProfileContextRequest(unittest.TestCase):

    def test_activity_only_request(self):

        request = SkillNormalizationRequest(
            queries=["Develop pipelines"]
        )

        self.assertIsNone(
            request.professional_background
        )

        self.assertIsNone(request.occupation_code)

    def test_professional_background_request(self):

        request = SkillNormalizationRequest(
            queries=["Develop pipelines"],
            professional_background=(
                "Data engineer using Python and SQL"
            )
        )

        self.assertIsNotNone(
            request.professional_background
        )

    def test_occupation_context_request(self):

        request = SkillNormalizationRequest(
            queries=["Develop pipelines"],
            occupation_code="15-2051.00"
        )

        self.assertEqual(
            request.occupation_code,
            "15-2051.00"
        )

    def test_conflicting_contexts_rejected(self):

        with self.assertRaises(ValidationError):

            SkillNormalizationRequest(
                queries=["Develop pipelines"],
                occupation_code="15-2051.00",
                professional_background=(
                    "Data engineer using Python and SQL"
                )
            )


if __name__ == "__main__":
    unittest.main()