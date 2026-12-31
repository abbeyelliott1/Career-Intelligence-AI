import unittest

from career_intelligence.rag.evidence import (
    build_occupation_evidence,
    build_evidence_collection,
    clean_number,
    clean_text
)


class TestRAGEvidence(unittest.TestCase):

    def setUp(self):

        self.occupation = {
            "occupation_code": "15-2051.00",
            "title": "Data Scientists",
            "key_tasks": "Analyze data and build models",
            "key_competencies": "Programming; Mathematics",
            "key_technologies": "Python; SQL",
            "typical_education": "Bachelor's Degree",
            "median_annual_wage": 120230,
            "projected_growth": 34.6,
            "bls_entry_education": "Bachelor's degree"
        }

    def test_evidence_construction(self):

        chunks = build_occupation_evidence(
            self.occupation
        )

        self.assertEqual(len(chunks), 5)

    def test_evidence_sources(self):

        chunks = build_occupation_evidence(
            self.occupation
        )

        sources = {
            chunk.source for chunk in chunks
        }

        self.assertEqual(
            sources,
            {"ONET", "BLS"}
        )

    def test_bls_classification(self):

        chunks = build_occupation_evidence(
            self.occupation
        )

        bls = next(
            chunk for chunk in chunks
            if chunk.source == "BLS"
        )

        self.assertEqual(
            bls.source_code,
            "15-2051"
        )

    def test_missing_data(self):

        chunks = build_occupation_evidence({
            "occupation_code": "15-2051.00",
            "title": "Data Scientists"
        })

        self.assertEqual(chunks, [])

    def test_duplicate_evidence(self):

        chunks = build_evidence_collection([
            self.occupation,
            self.occupation
        ])

        self.assertEqual(len(chunks), 5)

    def test_negative_growth_preserved(self):

        self.occupation["projected_growth"] = -3.5

        chunks = build_occupation_evidence(
            self.occupation
        )

        market = next(
            chunk for chunk in chunks
            if chunk.topic == "labor_market"
        )

        self.assertIn("-3.5%", market.text)

    def test_zero_growth_preserved(self):

        self.occupation["projected_growth"] = 0

        chunks = build_occupation_evidence(
            self.occupation
        )

        market = next(
            chunk for chunk in chunks
            if chunk.topic == "labor_market"
        )

        self.assertIn("0.0%", market.text)

    def test_invalid_numbers(self):

        self.assertIsNone(clean_number(float("nan")))
        self.assertIsNone(clean_number(float("inf")))
        self.assertIsNone(clean_number("unknown"))

    def test_empty_text(self):

        self.assertIsNone(clean_text(None))
        self.assertIsNone(clean_text(""))
        self.assertIsNone(clean_text("nan"))

    def test_serialization(self):

        chunk = build_occupation_evidence(
            self.occupation
        )[0]

        result = chunk.to_dict()

        self.assertIn("evidence_id", result)
        self.assertIn("source", result)
        self.assertIn("text", result)

    def test_search_text(self):

        chunk = build_occupation_evidence(
            self.occupation
        )[0]

        self.assertIn(
            "Data Scientists",
            chunk.search_text
        )

        self.assertIn(
            "tasks",
            chunk.search_text
        )


if __name__ == "__main__":

    unittest.main()
    