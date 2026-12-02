"""
test_pdf_export.py — Tests for PDF generation
"""
import pytest
from app import export_plan_to_pdf, sanitize_for_pdf


def test_sanitize_for_pdf():
    text = "Overview: 🟢 High Priority — Growth is 25% • Competitors: 💡 Innovation"
    sanitized = sanitize_for_pdf(text)
    assert "🟢" not in sanitized
    assert "💡" not in sanitized
    assert "—" not in sanitized
    assert "•" not in sanitized


def test_pdf_export_generation(sample_plan_data):
    pdf_bytes = export_plan_to_pdf(sample_plan_data)
    assert pdf_bytes is not None
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 500
    # PDF header starts with %PDF
    assert pdf_bytes.startswith(b"%PDF")
