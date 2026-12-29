import pandas as pd

from career_intelligence.config import PROJECT_ROOT

from career_intelligence.evaluation.evaluate_contextual_normalization import (
    main,
    CONTEXT_BY_DOMAIN
)


# --------------------------------------------------
# 1. PREVIOUSLY UNUSED BENCHMARK PROFILES
# --------------------------------------------------

HOLDOUT_CASES = [
    {
        "domain": "Sales",
        "query": (
            "I ask prospective clients about their budget "
            "and challenges, recommend suitable services, "
            "and respond to objections."
        ),
        "expected": [
            "Active Listening",
            "Persuasion",
            "Sales and Marketing"
        ]
    },
    {
        "domain": "Sales",
        "query": (
            "I follow up with customers after purchases, "
            "answer their concerns, and resolve disagreements "
            "about service agreements."
        ),
        "expected": [
            "Customer and Personal Service",
            "Negotiation",
            "Resolving Conflicts and Negotiating with Others"
        ]
    },
    {
        "domain": "Healthcare",
        "query": (
            "I record patients' vital signs in their charts "
            "and notify the care team when readings change "
            "unexpectedly."
        ),
        "expected": [
            "Monitoring",
            "Medicine and Dentistry",
            "Documenting/Recording Information"
        ]
    },
    {
        "domain": "Healthcare",
        "query": (
            "I explain discharge instructions and help "
            "patients understand how to follow their "
            "care plans."
        ),
        "expected": [
            "Medicine and Dentistry",
            "Instructing",
            "Assisting and Caring for Others"
        ]
    },
    {
        "domain": "Education",
        "query": (
            "I design classroom activities, grade assignments, "
            "and use test results to decide what pupils "
            "need to practice."
        ),
        "expected": [
            "Instructing",
            "Education and Training",
            "Monitoring"
        ]
    },
    {
        "domain": "Education",
        "query": (
            "I use pictures and hands-on activities to help "
            "children who struggle to understand fractions."
        ),
        "expected": [
            "Instructing",
            "Learning Strategies",
            "Mathematics"
        ]
    },
    {
        "domain": "Accounting",
        "query": (
            "I compare bank statements against ledger entries "
            "and investigate discrepancies before closing "
            "the books."
        ),
        "expected": [
            "Economics and Accounting",
            "Problem Sensitivity",
            "Analyzing Data or Information"
        ]
    },
    {
        "domain": "Accounting",
        "query": (
            "I calculate departmental spending forecasts "
            "and explain differences between actual expenses "
            "and planned budgets."
        ),
        "expected": [
            "Economics and Accounting",
            "Management of Financial Resources",
            "Mathematics"
        ]
    },
    {
        "domain": "Technology",
        "query": (
            "I trace intermittent application defects "
            "using system logs and modify source code "
            "to resolve the underlying problems."
        ),
        "expected": [
            "Programming",
            "Troubleshooting",
            "Computers and Electronics"
        ]
    },
    {
        "domain": "Technology",
        "query": (
            "I translate functional requirements into software "
            "component designs and assess how changes will "
            "affect overall system performance."
        ),
        "expected": [
            "Systems Analysis",
            "Programming",
            "Computers and Electronics"
        ]
    },
    {
        "domain": "Electrical Trades",
        "query": (
            "I use electrical testing instruments to locate "
            "faults in circuits and replace defective switches."
        ),
        "expected": [
            "Troubleshooting",
            "Repairing",
            "Equipment Maintenance"
        ]
    },
    {
        "domain": "Electrical Trades",
        "query": (
            "I interpret wiring diagrams and connect new "
            "outlets and fixtures according to electrical "
            "building standards."
        ),
        "expected": [
            "Installation",
            "Reading Comprehension",
            "Building and Construction"
        ]
    },

    # --------------------------------------------------
    # ADDITIONAL PROFESSIONAL DOMAINS
    # --------------------------------------------------

    {
        "domain": "Human Resources",
        "query": (
            "I review applicants' professional experience, "
            "conduct interviews, and determine which candidates "
            "should advance in the hiring process."
        ),
        "expected": [
            "Personnel and Human Resources",
            "Active Listening",
            "Judgment and Decision Making"
        ]
    },
    {
        "domain": "Graphic Design",
        "query": (
            "I sketch visual concepts and arrange typography, "
            "colors, and imagery to communicate a client's "
            "brand identity."
        ),
        "expected": [
            "Design",
            "Thinking Creatively",
            "Fine Arts"
        ]
    },
    {
        "domain": "Mechanical Engineering",
        "query": (
            "I calculate loads on mechanical components "
            "and redesign them to withstand expected "
            "operating stresses."
        ),
        "expected": [
            "Engineering and Technology",
            "Design",
            "Mathematics"
        ]
    },
    {
        "domain": "Marketing",
        "query": (
            "I compare survey responses and customer purchase "
            "patterns to determine which audiences an "
            "advertising campaign should target."
        ),
        "expected": [
            "Sales and Marketing",
            "Analyzing Data or Information",
            "Judgment and Decision Making"
        ]
    }
]


# --------------------------------------------------
# 2. EXTEND OCCUPATIONAL CONTEXT
# --------------------------------------------------

def build_holdout_context():

    context = CONTEXT_BY_DOMAIN.copy()

    catalog = pd.read_csv(
        PROJECT_ROOT
        / "data"
        / "processed"
        / "occupation_intelligence"
        / "occupation_catalog.csv"
    )

    additional_occupations = {
        "Human Resources": "Human Resources Specialists",
        "Graphic Design": "Graphic Designers",
        "Mechanical Engineering": "Mechanical Engineers",
        "Marketing": (
            "Market Research Analysts and Marketing Specialists"
        )
    }

    for domain, title in additional_occupations.items():

        matches = catalog[
            catalog["Title"] == title
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected one occupation for {title}, "
                f"found {len(matches)}"
            )

        context[domain] = matches.iloc[0]["ONET_SOC_Code"]

    return context


# --------------------------------------------------
# 3. EVALUATE WITHOUT CHANGING MODEL PARAMETERS
# --------------------------------------------------

if __name__ == "__main__":

    main(
        cases=HOLDOUT_CASES,
        context_by_domain=build_holdout_context(),
        output_prefix="contextual_normalization_holdout"
    )