"""
test_validators.py — Unit tests for PlanOutputValidator
"""
import pytest
from research_agent import PlanOutputValidator


def test_validator_passes_valid_plan(sample_plan_data):
    cleaned, issues = PlanOutputValidator.validate(sample_plan_data)
    assert len(issues) == 0
    assert cleaned["company_name"] == "Stripe"


def test_validator_detects_empty_and_unknown():
    invalid_data = {
        "company_overview": "Unknown",
        "financial_snapshot": "",
        "competitors": [],
        "key_executives": ["Patrick Collison — CEO"],
        "pain_points": ["Fraud spikes"],
    }
    cleaned, issues = PlanOutputValidator.validate(invalid_data)
    assert any("company_overview" in issue for issue in issues)
    assert any("financial_snapshot" in issue for issue in issues)
    assert any("competitors" in issue for issue in issues)


def test_validator_detects_vague_phrases():
    vague_data = {
        "company_overview": "Information is not available, please consult official website.",
        "financial_snapshot": "N/A",
        "competitors": ["Various competitors exist"],
        "key_executives": ["to be determined"],
        "pain_points": ["no data found"],
    }
    cleaned, issues = PlanOutputValidator.validate(vague_data)
    assert len(issues) == 5
    assert all("vague" in issue.lower() or "empty" in issue.lower() for issue in issues)


def test_validator_single_section_mode():
    data = {"financial_snapshot": "Revenue is not publicly disclosed."}
    cleaned, issues = PlanOutputValidator.validate(data, section_key="financial_snapshot")
    assert len(issues) == 1
    assert "financial_snapshot" in issues[0]

    valid_data = {"financial_snapshot": "Revenue: $5B (2024) | Market Cap: $40B"}
    _, no_issues = PlanOutputValidator.validate(valid_data, section_key="financial_snapshot")
    assert len(no_issues) == 0
