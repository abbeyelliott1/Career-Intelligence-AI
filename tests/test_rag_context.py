import json
import unittest

from career_intelligence.rag.context_builder import (
    build_advisor_context,
    build_source_context,
    build_profile_context
)


class TestRAGContext(unittest.TestCase):

    def setUp(self):

        self.evidence = {
            "evidence_id": "15-2051.00:onet:technology",
            "source": "ONET",
            "source_code": "15-2051.00",
            "occupation_code": "15-2051.00",
            "occupation_title": "Data Scientists",
            "topic": "technology",
            "text": "Relevant technologies include Python and SQL.",
            "similarity": 0.85,
            "rank": 1
        }

        self.result = {
            "question": "What technologies should I learn?",
            "evidence": [self.evidence]
        }

    def test_question_preserved(self):

        context = build_advisor_context(
            self.result
        )

        self.assertEqual(
            context.question,
            self.result["question"]
        )

    def test_source_reference(self):

        context = build_advisor_context(
            self.result
        )

        self.assertEqual(
            context.sources[0]["reference"],
            "E1"
        )

    def test_source_provenance(self):

        context = build_advisor_context(
            self.result
        )

        self.assertEqual(
            context.sources[0]["source"],
            "ONET"
        )

        self.assertEqual(
            context.sources[0]["source_code"],
            "15-2051.00"
        )

    def test_duplicate_sources(self):

        sources = build_source_context([
            self.evidence,
            self.evidence
        ])

        self.assertEqual(len(sources), 1)

    def test_source_limit(self):

        second = {
            **self.evidence,
            "evidence_id": "second-evidence"
        }

        sources = build_source_context(
            [self.evidence, second],
            max_sources=1
        )

        self.assertEqual(len(sources), 1)

    def test_missing_source_field(self):

        invalid = {
            **self.evidence,
            "source": None
        }

        with self.assertRaises(ValueError):

            build_source_context([invalid])

    def test_missing_evidence(self):

        context = build_advisor_context({
            "question": "What should I learn?",
            "evidence": []
        })

        self.assertFalse(context.has_evidence)

    def test_profile_field_filtering(self):

        profile = build_profile_context({
            "background": "Data engineering",
            "unapproved_field": "Sensitive information"
        })

        self.assertIn("background", profile)

        self.assertNotIn(
            "unapproved_field",
            profile
        )

    def test_learning_goals_are_separate(self):

        profile = build_profile_context({
            "reported_skills": ["Python"],
            "learning_goals": ["Machine Learning"]
        })

        self.assertEqual(
            profile["reported_skills"],
            ["Python"]
        )

        self.assertEqual(
            profile["learning_goals"],
            ["Machine Learning"]
        )

    def test_prompt_serialization(self):

        context = build_advisor_context(
            self.result
        )

        payload = json.loads(
            context.to_prompt()
        )

        self.assertEqual(
            payload["retrieved_evidence"][0]["reference"],
            "E1"
        )

    def test_similarity_not_exposed_to_llm(self):

        context = build_advisor_context(
            self.result
        )

        self.assertNotIn(
            "similarity",
            context.sources[0]
        )


if __name__ == "__main__":

    unittest.main()