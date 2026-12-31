import unittest

from unittest.mock import Mock
from types import SimpleNamespace

from career_intelligence.rag.context_builder import (
    AdvisorContext
)

from career_intelligence.rag.gemini_advisor import (
    GeminiAdvisor,
    validate_citations
)


class TestRAGGeneration(unittest.TestCase):

    def setUp(self):

        self.sources = [
            {
                "reference": "E1",
                "source": "BLS",
                "occupation_title": "Data Scientists",
                "text": "Median annual wage: $120,230."
            }
        ]

        self.context = AdvisorContext(
            question="What is the median salary?",
            profile={},
            sources=self.sources
        )

        self.client = Mock()

        self.advisor = GeminiAdvisor(
            client=self.client,
            model="test-model"
        )

    def set_response(self, text):

        self.client.models.generate_content.return_value = (
            SimpleNamespace(text=text)
        )

    def test_valid_citation(self):

        result = validate_citations(
            "The median annual wage is $120,230. [E1]",
            self.sources
        )

        self.assertTrue(result["passed"])

    def test_unknown_citation(self):

        result = validate_citations(
            "The salary is $120,230. [E99]",
            self.sources
        )

        self.assertFalse(result["passed"])

        self.assertEqual(
            result["unknown_references"],
            ["E99"]
        )

    def test_missing_citation(self):

        result = validate_citations(
            "The median annual wage is $120,230.",
            self.sources
        )

        self.assertFalse(result["passed"])

    def test_valid_response(self):

        self.set_response(
            "The median annual wage is $120,230. [E1]"
        )

        result = self.advisor.answer(
            self.context
        )

        self.assertEqual(
            result["status"],
            "generated"
        )

        self.assertEqual(
            len(result["sources"]),
            1
        )

    def test_invalid_response_rejected(self):

        self.set_response(
            "The median annual wage is $999,999. [E99]"
        )

        result = self.advisor.answer(
            self.context
        )

        self.assertEqual(
            result["status"],
            "invalid_citations"
        )

        self.assertNotIn(
            "$999,999",
            result["answer"]
        )

    def test_no_evidence_skips_model(self):

        context = AdvisorContext(
            question="What should I learn?",
            profile={},
            sources=[]
        )

        result = self.advisor.answer(context)

        self.assertEqual(
            result["status"],
            "no_evidence"
        )

        self.client.models.generate_content.assert_not_called()

    def test_empty_model_response(self):

        self.set_response("")

        result = self.advisor.answer(
            self.context
        )

        self.assertEqual(
            result["status"],
            "empty_response"
        )


if __name__ == "__main__":

    unittest.main()
    