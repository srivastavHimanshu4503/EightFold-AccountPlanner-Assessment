"""
test_pptx_export.py — Unit tests for PowerPoint Presentation Exporter
"""
import io
import pytest
from pptx import Presentation
from pptx_exporter import PresentationExporter, export_plan_to_pptx


def test_pptx_export_generation(sample_plan_data):
    pptx_bytes = export_plan_to_pptx(sample_plan_data)
    assert pptx_bytes is not None
    assert isinstance(pptx_bytes, bytes)
    assert len(pptx_bytes) > 1000

    # PPTX files are ZIP packages starting with PK signature
    assert pptx_bytes.startswith(b"PK\x03\x04")


def test_pptx_deck_structure_and_slides(sample_plan_data):
    pptx_bytes = PresentationExporter.generate_deck(sample_plan_data)
    prs = Presentation(io.BytesIO(pptx_bytes))

    # Exactly 5 structured slides: Cover, Overview/Fin, Comp/Exec, Priorities/Pains, Pitch/Action
    assert len(prs.slides) == 5

    # Check slide dimensions (16:9 widescreen = 13.333 x 7.5 inches)
    assert round(prs.slide_width.inches, 2) == 13.33
    assert round(prs.slide_height.inches, 2) == 7.5

    # Slide 1 (Cover): Contains company name and sales goal
    cover_text = " ".join(
        shape.text for shape in prs.slides[0].shapes if shape.has_text_frame
    )
    assert "STRIPE" in cover_text
    assert "fraud detection" in cover_text.lower()
