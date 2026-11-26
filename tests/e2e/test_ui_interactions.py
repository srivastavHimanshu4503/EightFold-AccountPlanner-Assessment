"""
tests/e2e/test_ui_interactions.py — Playwright E2E tests for user interactions, plan rendering,
confidence badges, and quick action buttons.
"""
from __future__ import annotations

import re
import pytest
from playwright.sync_api import Page, expect


def send_chat_message(page: Page, text: str) -> None:
    """Helper that types a message into the Chainlit textarea and submits it."""
    textarea = page.locator("textarea")
    textarea.wait_for(state="visible", timeout=10000)
    textarea.fill(text)
    textarea.press("Enter")


def test_export_guard_when_no_active_plan(page: Page):
    """
    Verifies that attempting to export when no plan has been researched
    displays a polite guardrail notice to the user.
    """
    send_chat_message(page, "export pdf")

    # Expect the guardrail message to appear
    guard_msg = page.locator("text=No active plan to export. Research a company first!")
    guard_msg.wait_for(state="visible", timeout=15000)
    expect(guard_msg).to_be_visible()


def test_load_demo_plan_and_verify_rendering(page: Page):
    """
    Verifies that triggering the demo plan shortcut:
    1. Loads the Stripe account plan.
    2. Renders progressive section blocks.
    3. Renders confidence badges (🟢 HIGH, 🟡 MEDIUM).
    4. Renders Quick Action buttons.
    """
    send_chat_message(page, "/demo")

    # Verify Quick Actions header appears, indicating rendering is fully complete
    quick_actions_header = page.locator("text=Quick Actions:")
    quick_actions_header.wait_for(state="visible", timeout=25000)
    expect(quick_actions_header).to_be_visible()

    # Verify confirmation and main header
    demo_confirm = page.locator("text=Loaded Demo Account Plan for Stripe")
    expect(demo_confirm).to_be_visible()

    # Verify core section headings are rendered using specific h4 tags
    expect(page.locator("h4:has-text('Company Overview')")).to_be_visible()
    expect(page.locator("h4:has-text('Financial Snapshot')")).to_be_visible()
    expect(page.locator("h4:has-text('Top Competitors')")).to_be_visible()
    expect(page.locator("h4:has-text('Pain Points')")).to_be_visible()
    expect(page.locator("h4:has-text('Value Proposition')")).to_be_visible()
    expect(page.locator("h4:has-text('Action Plan')")).to_be_visible()

    # Verify confidence badges are visually rendered
    # HIGH badge (green circle) and MEDIUM badge (yellow circle)
    expect(page.locator("text=HIGH confidence").first).to_be_visible()
    expect(page.locator("text=MEDIUM confidence").first).to_be_visible()

    # Verify source citations are rendered
    expect(page.locator("text=stripe.com").first).to_be_visible()

    # Verify Quick Action buttons are present and visible
    expect(page.locator("button:has-text('PDF')")).to_be_visible()
    expect(page.locator("button:has-text('Slides (.pptx)')")).to_be_visible()
    expect(page.locator("button:has-text('Markdown')")).to_be_visible()
    expect(page.locator("button:has-text('Refresh Pain Points')")).to_be_visible()
    expect(page.locator("button:has-text('Refresh Financials')")).to_be_visible()


def test_quick_action_button_click(page: Page):
    """
    Verifies clicking an action button (e.g. Markdown export button) executes the
    registered callback and delivers the export asset without reloading the page.
    """
    # Load demo plan first
    send_chat_message(page, "/demo")
    page.locator("text=Quick Actions:").wait_for(state="visible", timeout=25000)

    # Click the Markdown export button
    md_button = page.locator("button:has-text('Markdown')")
    md_button.wait_for(state="visible", timeout=10000)
    md_button.click()

    # Expect markdown file delivery message
    delivery_msg = page.locator("text=Markdown Account Plan for Stripe ready for download:")
    delivery_msg.wait_for(state="visible", timeout=15000)
    expect(delivery_msg).to_be_visible()

    # Expect the file element with .md extension to be present
    expect(page.locator("text=Stripe_Account_Plan.md")).to_be_visible()
