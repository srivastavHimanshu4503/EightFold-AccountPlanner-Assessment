"""
tests/e2e/test_ui_exports.py — Playwright E2E tests for multi-format document exports
(PDF via fpdf2, PowerPoint via python-pptx, and Markdown).
"""
from __future__ import annotations

import pytest
from playwright.sync_api import Page, expect


def send_chat_message(page: Page, text: str) -> None:
    """Helper that types a message into the Chainlit textarea and submits it."""
    textarea = page.locator("textarea")
    textarea.wait_for(state="visible", timeout=10000)
    textarea.fill(text)
    textarea.press("Enter")


def ensure_demo_plan(page: Page) -> None:
    """Ensures an active plan is loaded in the session before running export assertions."""
    send_chat_message(page, "/demo")
    page.locator("text=Quick Actions:").wait_for(state="visible", timeout=25000)
    page.locator("text=Suggested next steps:").wait_for(state="visible", timeout=25000)
    page.wait_for_timeout(500)


def test_plan_exports_all_formats_via_quick_actions(page: Page):
    """
    End-to-end verification of multi-format exports using Chainlit interactive quick action buttons:
    1. Click 'PDF' button -> asserts Stripe_Account_Plan.pdf delivery.
    2. Click 'Slides (.pptx)' button -> asserts Stripe_Account_Plan.pptx delivery.
    3. Click 'Markdown' button -> asserts Stripe_Account_Plan.md delivery.
    """
    ensure_demo_plan(page)

    # 1. Export PDF via Quick Action button
    pdf_btn = page.locator("button:has-text('PDF')")
    pdf_btn.wait_for(state="visible", timeout=10000)
    pdf_btn.click()
    expect(page.locator("text=Stripe_Account_Plan.pdf").first).to_be_visible(timeout=25000)

    # 2. Export PowerPoint slides via Quick Action button
    pptx_btn = page.locator("button:has-text('Slides (.pptx)')")
    pptx_btn.wait_for(state="visible", timeout=10000)
    pptx_btn.click()
    expect(page.locator("text=Stripe_Account_Plan.pptx").first).to_be_visible(timeout=25000)

    # 3. Export Markdown via Quick Action button
    md_btn = page.locator("button:has-text('Markdown')")
    md_btn.wait_for(state="visible", timeout=10000)
    md_btn.click()
    expect(page.locator("text=Stripe_Account_Plan.md").first).to_be_visible(timeout=25000)


def test_plan_exports_via_conversational_prompts(page: Page):
    """
    End-to-end verification of exports triggered via natural language prompts:
    1. 'download plan as pdf' -> fpdf2 generation.
    2. 'export powerpoint slides' -> python-pptx generation.
    3. 'export as markdown' -> markdown generation.
    """
    ensure_demo_plan(page)

    # 1. PDF prompt export
    send_chat_message(page, "download plan as pdf")
    expect(page.locator("text=Stripe_Account_Plan.pdf").first).to_be_visible(timeout=25000)

    # 2. PPTX prompt export
    send_chat_message(page, "export powerpoint slides")
    expect(page.locator("text=Stripe_Account_Plan.pptx").first).to_be_visible(timeout=25000)

    # 3. Markdown prompt export
    send_chat_message(page, "export as markdown")
    expect(page.locator("text=Stripe_Account_Plan.md").first).to_be_visible(timeout=25000)
