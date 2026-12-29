import json
import unittest
from unittest.mock import Mock

import pandas as pd

from career_intelligence.services.career_service import (
    CareerService,
    clean_terms,
    to_records
)

from career_intelligence.skills.skill_gap_analyzer import (
    match_skill
)


class TestServiceUtilities(unittest.TestCase):

    def test_clean_terms(self):

        result = clean_terms([
            " Python ",
            "SQL",
            "",
            "Python"
        ])

        self.assertEqual(
            result,
            ["Python", "SQL"]
        )

    def test_invalid_skill_input(self):

        with self.assertRaises(ValueError):
            clean_terms("Python")

    def test_json_serialization(self):

        frame = pd.DataFrame({
            "Title": ["Data Scientists"],
            "Rank": [float("nan")]
        })

        records = to_records(frame)

        self.assertIsNone(records[0]["Rank"])

        # Confirm strict JSON compatibility.
        json.dumps(records, allow_nan=False)


class TestSkillEvidence(unittest.TestCase):

    def test_exact_technology_match(self):

        result = match_skill(
            "Python",
            ["Python"],
            technology=True
        )

        self.assertEqual(result, "Python")

    def test_standardized_alias(self):

        result = match_skill(
            "Structured query language SQL",
            ["SQL"],
            technology=True
        )

        self.assertEqual(result, "SQL")

    def test_no_unverified_sql_experience(self):

        result = match_skill(
            "Microsoft SQL Server",
            ["SQL"],
            technology=True
        )

        self.assertEqual(result, "")

    def test_no_unverified_aws_experience(self):

        result = match_skill(
            "Amazon Web Services AWS CloudFormation",
            ["AWS"],
            technology=True
        )

        self.assertEqual(result, "")

    def test_no_unverified_salesforce_experience(self):

        result = match_skill(
            "Salesforce Visualforce",
            ["Salesforce"],
            technology=True
        )

        self.assertEqual(result, "")


class TestSkillAssessment(unittest.TestCase):

    def test_empty_occupational_data(self):

        result = CareerService.summarize_assessment(
            pd.DataFrame(),
            top_n=5
        )

        self.assertFalse(result["data_available"])
        self.assertEqual(result["priority_to_assess"], [])

    def test_assessment_partitioning(self):

        frame = pd.DataFrame({
            "Element Name": [
                "Programming",
                "Systems Analysis",
                "Mathematics",
                "Active Listening"
            ],
            "Status": [
                "Reported skill",
                "Development goal",
                "Not assessed",
                "Not assessed"
            ]
        })

        result = CareerService.summarize_assessment(
            frame,
            top_n=1
        )

        self.assertTrue(result["data_available"])

        self.assertEqual(
            len(result["reported_or_learning"]),
            2
        )

        self.assertEqual(
            len(result["priority_to_assess"]),
            1
        )

        self.assertEqual(
            result["priority_to_assess"][0]["Element Name"],
            "Mathematics"
        )


class TestProfileOrchestration(unittest.TestCase):

    def setUp(self):

        # Construct without loading real model artifacts.
        self.service = CareerService.__new__(
            CareerService
        )

        self.service.profiles = pd.DataFrame({
            "ONET_SOC_Code": ["15-2051.00"]
        })

        self.service.competency_catalog = pd.DataFrame({
            "Label": ["Programming"]
        })

        self.service.recommend = Mock(
            return_value=[
                {
                    "occupation_code": "15-2051.00",
                    "title": "Data Scientists"
                }
            ]
        )

        self.service.suggest_competencies = Mock(
            return_value=[
                {
                    "query": "Develop software",
                    "suggestions": [
                        {"Label": "Programming"}
                    ],
                    "requires_confirmation": True
                }
            ]
        )

        self.service.assess_skills = Mock(
            return_value={"occupation_code": "15-2051.00"}
        )

    def test_profile_without_target_occupation(self):

        result = self.service.analyze_profile(
            background="Python and SQL",
            interests="Machine learning"
        )

        self.assertEqual(
            len(result["recommendations"]),
            1
        )

        self.assertIsNone(
            result["skill_assessment"]
        )

        self.service.assess_skills.assert_not_called()

    def test_explicit_skill_evidence_only(self):

        self.service.analyze_profile(
            background="Python and SQL",
            interests="Machine learning",
            skill_queries=["Develop software"],
            reported_skills=["Python"],
            learning_goals=["Statistics"],
            target_occupation="15-2051.00"
        )

        self.service.assess_skills.assert_called_once_with(
            occupation_code="15-2051.00",
            reported_skills=["Python"],
            learning_goals=["Statistics"]
        )

    def test_context_is_not_inferred_from_target(self):

        self.service.analyze_profile(
            background="Python and SQL",
            interests="Machine learning",
            skill_queries=["Develop software"],
            target_occupation="15-2051.00"
        )

        self.service.suggest_competencies.assert_called_once_with(
            queries=["Develop software"],
            occupation_code=None
        )


if __name__ == "__main__":
    unittest.main()