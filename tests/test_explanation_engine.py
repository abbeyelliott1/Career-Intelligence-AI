import unittest

from career_intelligence.recommendations.explanation_engine import (
    explain_recommendation
)


class TestExplanationEngine(unittest.TestCase):

    def test_weighted_contributions(self):

        result = explain_recommendation(
            background_rank=1,
            interest_rank=2,
            background_score=1.0,
            interest_score=0.8,
            interest_weight=0.25,
            personalized_score=0.95
        )

        self.assertAlmostEqual(
            result["background"]["weighted_contribution"],
            0.75
        )

        self.assertAlmostEqual(
            result["interests"]["weighted_contribution"],
            0.20
        )

    def test_missing_interest_rank(self):

        result = explain_recommendation(
            background_rank=1,
            interest_rank=None,
            background_score=1.0,
            interest_score=0.0,
            interest_weight=0.25,
            personalized_score=0.75
        )

        self.assertFalse(result["interests"]["retrieved"])

        self.assertEqual(
            result["interests"]["weighted_contribution"],
            0
        )

    def test_primary_signal(self):

        result = explain_recommendation(
            background_rank=2,
            interest_rank=1,
            background_score=0.8,
            interest_score=1.0,
            interest_weight=0.75,
            personalized_score=0.95
        )

        self.assertEqual(
            result["primary_signal"],
            "interests"
        )

    def test_balanced_signals(self):

        result = explain_recommendation(
            background_rank=1,
            interest_rank=1,
            background_score=1.0,
            interest_score=1.0,
            interest_weight=0.5,
            personalized_score=1.0
        )

        self.assertEqual(
            result["primary_signal"],
            "balanced"
        )

    def test_inconsistent_score(self):

        with self.assertRaises(ValueError):

            explain_recommendation(
                background_rank=1,
                interest_rank=1,
                background_score=1.0,
                interest_score=1.0,
                interest_weight=0.5,
                personalized_score=0.6
            )

    def test_invalid_interest_weight(self):

        with self.assertRaises(ValueError):

            explain_recommendation(
                background_rank=1,
                interest_rank=1,
                background_score=1.0,
                interest_score=1.0,
                interest_weight=1.5,
                personalized_score=1.0
            )

    def test_score_is_not_probability(self):

        result = explain_recommendation(
            background_rank=1,
            interest_rank=1,
            background_score=1.0,
            interest_score=1.0,
            interest_weight=0.5,
            personalized_score=1.0
        )

        self.assertFalse(result["score_is_probability"])


if __name__ == "__main__":
    unittest.main()