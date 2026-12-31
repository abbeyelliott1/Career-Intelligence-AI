"""Gemini-powered generation using retrieved career evidence."""

import os
import re

from dotenv import load_dotenv
from google import genai
from google.genai import types

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.rag.context_builder import (
    SYSTEM_INSTRUCTION,
    AdvisorContext
)


# --------------------------------------------------
# 1. CITATION VALIDATION
# --------------------------------------------------

def validate_citations(answer, sources):

    allowed = {
        source["reference"]
        for source in sources
    }

    references = []

    # Identify references inside citation brackets.

    for group in re.findall(
        r"\[([^\[\]\n]+)\]",
        answer
    ):

        references.extend(
            re.findall(r"\bE\d+\b", group)
        )

    references = list(
        dict.fromkeys(references)
    )

    unknown = [
        reference
        for reference in references
        if reference not in allowed
    ]

    return {
        "references": references,
        "unknown_references": unknown,
        "passed": bool(references) and not unknown
    }


# --------------------------------------------------
# 2. GEMINI ADVISOR
# --------------------------------------------------

class GeminiAdvisor:

    def __init__(self, client, model):

        self.client = client
        self.model = model

    @classmethod
    def from_environment(cls):

        load_dotenv(
            PROJECT_ROOT / ".env",
            override=False
        )

        api_key = os.getenv("GEMINI_API_KEY")

        model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.8-flash"
        ).strip()

        if not api_key:

            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

        if not model:

            raise RuntimeError(
                "GEMINI_MODEL is not configured."
            )

        client = genai.Client(
            api_key=api_key
        )

        return cls(
            client=client,
            model=model
        )

    # ----------------------------------------------
    # 3. GENERATE A GROUNDED RESPONSE
    # ----------------------------------------------

    def answer(
        self,
        context: AdvisorContext
    ):

        # Do not make an external model request
        # if no source evidence was retrieved.

        if not context.has_evidence:

            return {
                "status": "no_evidence",
                "answer": (
                    "I could not retrieve enough occupational "
                    "evidence to answer this question reliably."
                ),
                "sources": [],
                "model": self.model,
                "citation_validation": None
            }

        try:

            response = (
                self.client.models.generate_content(
                    model=self.model,
                    contents=context.to_prompt(),
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            SYSTEM_INSTRUCTION
                        ),
                        max_output_tokens=4096
                    )
                )
            )

        except genai.errors.APIError as error:

            raise RuntimeError(
                f"Gemini request failed: HTTP {error.code}."
            ) from None

        answer = (
            response.text or ""
        ).strip()

        if not answer:

            return {
                "status": "empty_response",
                "answer": (
                    "The language model did not return "
                    "a usable response."
                ),
                "sources": [],
                "model": self.model,
                "citation_validation": None
            }

        citation_validation = validate_citations(
            answer,
            context.sources
        )

        # Reject responses with missing or
        # fabricated evidence references.

        if not citation_validation["passed"]:

            return {
                "status": "invalid_citations",
                "answer": (
                    "I could not verify the evidence references "
                    "in the generated answer."
                ),
                "sources": [],
                "model": self.model,
                "citation_validation": citation_validation
            }

        cited_references = set(
            citation_validation["references"]
        )

        cited_sources = [
            source
            for source in context.sources
            if source["reference"] in cited_references
        ]

        return {
            "status": "generated",
            "answer": answer,
            "sources": cited_sources,
            "model": self.model,
            "citation_validation": citation_validation
        }