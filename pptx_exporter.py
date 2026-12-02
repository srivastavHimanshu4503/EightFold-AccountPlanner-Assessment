"""
pptx_exporter.py — Executive PowerPoint Presentation Exporter
=============================================================
Generates a polished, 5-slide 16:9 widescreen presentation (.pptx)
from structured AccountPlan data for executive briefings and sales meetings.
"""
from __future__ import annotations

import io
import logging
from typing import Any, Dict, List, Optional

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

logger = logging.getLogger("pptx_exporter")


class PresentationExporter:
    """Generates branded, widescreen 16:9 PowerPoint decks from Account Plan states."""

    # Enterprise styling palette
    NAVY_PRIMARY = RGBColor(20, 30, 80)
    ACCENT_BLUE = RGBColor(0, 120, 215)
    LIGHT_BG = RGBColor(245, 247, 252)
    TEXT_DARK = RGBColor(40, 40, 45)
    TEXT_MUTED = RGBColor(100, 105, 115)
    WHITE = RGBColor(255, 255, 255)
    CARD_BORDER = RGBColor(215, 225, 240)

    @classmethod
    def generate_deck(cls, plan_data: Dict[str, Any]) -> bytes:
        """Assembles a 5-slide executive presentation and returns .pptx file bytes."""
        prs = Presentation()
        prs.slide_width = Inches(13.333)  # 16:9 widescreen
        prs.slide_height = Inches(7.5)
        blank_layout = prs.slide_layouts[6]

        company = plan_data.get("company_name", "Target Account").upper()
        goal = plan_data.get("user_goal", "General Research")

        # ── Slide 1: Cover Slide ──────────────────────────────────────────────
        s1 = prs.slides.add_slide(blank_layout)
        cls._build_cover_slide(s1, company, goal)

        # ── Slide 2: Overview & Financial Snapshot ────────────────────────────
        s2 = prs.slides.add_slide(blank_layout)
        cls._build_overview_and_financials_slide(s2, plan_data)

        # ── Slide 3: Competitors & Executive Leadership ───────────────────────
        s3 = prs.slides.add_slide(blank_layout)
        cls._build_competitors_and_executives_slide(s3, plan_data)

        # ── Slide 4: Strategic Priorities & Pain Points ───────────────────────
        s4 = prs.slides.add_slide(blank_layout)
        cls._build_priorities_and_pain_points_slide(s4, plan_data)

        # ── Slide 5: Value Proposition & Action Plan ──────────────────────────
        s5 = prs.slides.add_slide(blank_layout)
        cls._build_pitch_and_action_slide(s5, plan_data)

        buf = io.BytesIO()
        prs.save(buf)
        logger.info("Successfully generated PPTX deck for '%s' (%d bytes).", company, len(buf.getvalue()))
        return buf.getvalue()

    @classmethod
    def _add_slide_header(cls, slide, title: str, subtitle: str = "") -> None:
        """Adds a consistent top navigation banner to slides."""
        tb = slide.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.7), Inches(0.9))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(24)
        p.font.bold = True
        p.font.color.rgb = cls.NAVY_PRIMARY

        if subtitle:
            p2 = tf.add_paragraph()
            p2.text = subtitle
            p2.font.size = Pt(12)
            p2.font.color.rgb = cls.ACCENT_BLUE
            p2.space_before = Pt(3)

    @classmethod
    def _add_content_card(
        cls,
        slide,
        left: Inches,
        top: Inches,
        width: Inches,
        height: Inches,
        card_title: str,
        items: List[str],
        title_color: Optional[RGBColor] = None,
    ) -> None:
        """Draws a card shape with title and structured bullet points."""
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
        shape.fill.solid()
        shape.fill.fore_color.rgb = cls.LIGHT_BG
        shape.line.color.rgb = cls.CARD_BORDER
        shape.line.width = Pt(1)

        tb = slide.shapes.add_textbox(left + Inches(0.3), top + Inches(0.3), width - Inches(0.6), height - Inches(0.6))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = 0

        # Title
        p_title = tf.paragraphs[0]
        p_title.text = card_title
        p_title.font.size = Pt(16)
        p_title.font.bold = True
        p_title.font.color.rgb = title_color or cls.NAVY_PRIMARY
        p_title.space_after = Pt(10)

        # Content bullets
        for item in items:
            p = tf.add_paragraph()
            p.text = item
            p.font.size = Pt(12)
            p.font.color.rgb = cls.TEXT_DARK
            p.space_after = Pt(6)

    # ── Slide Builders ────────────────────────────────────────────────────────

    @classmethod
    def _build_cover_slide(cls, slide, company: str, goal: str) -> None:
        # Dark Navy Hero Banner
        banner = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        banner.fill.solid()
        banner.fill.fore_color.rgb = cls.NAVY_PRIMARY
        banner.line.fill.background()

        tb = slide.shapes.add_textbox(Inches(1.2), Inches(2.2), Inches(10.9), Inches(3.2))
        tf = tb.text_frame
        tf.word_wrap = True

        p1 = tf.paragraphs[0]
        p1.text = "STRATEGIC ACCOUNT PLAN"
        p1.font.size = Pt(16)
        p1.font.bold = True
        p1.font.color.rgb = cls.ACCENT_BLUE

        p2 = tf.add_paragraph()
        p2.text = company
        p2.font.size = Pt(44)
        p2.font.bold = True
        p2.font.color.rgb = cls.WHITE
        p2.space_before = Pt(8)

        p3 = tf.add_paragraph()
        p3.text = f"Target Sales Goal: {goal}"
        p3.font.size = Pt(18)
        p3.font.color.rgb = cls.WHITE
        p3.space_before = Pt(14)

    @classmethod
    def _build_overview_and_financials_slide(cls, slide, plan_data: Dict[str, Any]) -> None:
        cls._add_slide_header(slide, "Company Overview & Financial Profile", "Core business model and market sizing")

        overview_text = str(plan_data.get("company_overview", "Unknown"))
        market_tam = str(plan_data.get("market_revenue", "Unknown"))
        fin_snapshot = str(plan_data.get("financial_snapshot", "Unknown"))

        # Left Card: Overview & TAM
        cls._add_content_card(
            slide,
            left=Inches(0.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="🏢 Business Overview & Market Size",
            items=[
                f"Business Summary:\n{overview_text}",
                f"Total Addressable Market (TAM):\n{market_tam}",
            ],
        )

        # Right Card: Financial Snapshot
        cls._add_content_card(
            slide,
            left=Inches(6.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="💰 Financial Snapshot & Growth",
            items=[
                f"Key Metrics:\n{fin_snapshot}",
                "Confidence Rating: " + str(plan_data.get("data_confidence", {}).get("financial_snapshot", "HIGH")),
            ],
            title_color=cls.ACCENT_BLUE,
        )

    @classmethod
    def _build_competitors_and_executives_slide(cls, slide, plan_data: Dict[str, Any]) -> None:
        cls._add_slide_header(slide, "Competitive Landscape & Key Stakeholders", "Top industry rivals and relevant decision-makers")

        competitors = plan_data.get("competitors", [])
        executives = plan_data.get("key_executives", [])

        comp_items = [f"• {c}" for c in competitors[:4]] if competitors else ["No competitors listed."]
        exec_items = [f"• {e}" for e in executives[:4]] if executives else ["No executives listed."]

        cls._add_content_card(
            slide,
            left=Inches(0.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="⚔️ Top Named Competitors",
            items=comp_items,
        )

        cls._add_content_card(
            slide,
            left=Inches(6.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="👥 Key Executives & Stakeholders",
            items=exec_items,
            title_color=cls.ACCENT_BLUE,
        )

    @classmethod
    def _build_priorities_and_pain_points_slide(cls, slide, plan_data: Dict[str, Any]) -> None:
        cls._add_slide_header(slide, "Strategic Focus & Identified Pain Points", "Current roadmap priorities mapped against sales triggers")

        priorities = plan_data.get("strategic_priorities", [])
        pain_points = plan_data.get("pain_points", [])

        pri_items = [f"• {p}" for p in priorities[:4]] if priorities else ["No initiatives recorded."]
        pain_items = [f"• {p}" for p in pain_points[:4]] if pain_points else ["No pain points recorded."]

        cls._add_content_card(
            slide,
            left=Inches(0.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="🎯 Active Strategic Initiatives",
            items=pri_items,
        )

        cls._add_content_card(
            slide,
            left=Inches(6.8),
            top=Inches(1.6),
            width=Inches(5.7),
            height=Inches(5.2),
            card_title="⚠️ Key Pain Points & Headwinds",
            items=pain_items,
            title_color=cls.NAVY_PRIMARY,
        )

    @classmethod
    def _build_pitch_and_action_slide(cls, slide, plan_data: Dict[str, Any]) -> None:
        cls._add_slide_header(slide, "Value Proposition & Recommended Action Plan", "Execution roadmap and custom sales messaging")

        vp_text = str(plan_data.get("value_proposition", "Unknown"))
        actions = plan_data.get("action_plan", [])
        action_items = [f"Step {i+1}: {a}" for i, a in enumerate(actions[:4])] if actions else ["No steps recorded."]

        cls._add_content_card(
            slide,
            left=Inches(0.8),
            top=Inches(1.6),
            width=Inches(11.7),
            height=Inches(2.4),
            card_title="💡 Tailored Value Proposition",
            items=[vp_text],
            title_color=cls.ACCENT_BLUE,
        )

        cls._add_content_card(
            slide,
            left=Inches(0.8),
            top=Inches(4.3),
            width=Inches(11.7),
            height=Inches(2.6),
            card_title="🚀 Immediate Action Plan (Next Steps)",
            items=action_items,
        )


def export_plan_to_pptx(plan_data: Dict[str, Any]) -> bytes:
    """Convenience function for external callers."""
    return PresentationExporter.generate_deck(plan_data)
