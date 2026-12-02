"""
tests/e2e/test_ui_landing.py — Playwright E2E tests for Chainlit landing page and initial state
"""
from __future__ import annotations

import re
import pytest
from playwright.sync_api import Page, expect


def test_landing_page_title(page: Page):
    """Verifies that the Chainlit web interface loads and has the expected title."""
    expect(page).to_have_title(re.compile(r"Assistant|Chainlit", re.IGNORECASE))


def test_welcome_message_rendered(page: Page):
    """
    Verifies that upon connecting to the chat session, the agent's welcome greeting
    is displayed with starter tips and capabilities.
    """
    # Wait for the welcome message to be rendered in the DOM
    welcome_locator = page.locator("text=Enterprise Research Agent — Ready")
    welcome_locator.wait_for(state="visible", timeout=15000)
    expect(welcome_locator).to_be_visible()

    # Verify key starter prompts are present
    expect(page.locator("text=Research Stripe")).to_be_visible()
    expect(page.locator("text=Compare Netflix vs Disney+")).to_be_visible()


def test_chat_input_ready(page: Page):
    """
    Verifies that the user input textarea is visible, enabled, and accepts keyboard input.
    """
    textarea = page.locator("textarea")
    expect(textarea).to_be_visible()
    expect(textarea).to_be_enabled()

    # Type a draft message and verify value
    textarea.fill("Draft research prompt")
    expect(textarea).to_have_value("Draft research prompt")

    # Clear input
    textarea.fill("")
    expect(textarea).to_have_value("")


def test_power_commands_guidance(page: Page):
    """
    Verifies that the welcome message includes guidance on power commands such as
    refreshing sections and exporting documents.
    """
    expect(page.locator("text=Power commands:")).to_be_visible()
    expect(page.locator("text=Download plan as PDF")).to_be_visible()
    expect(page.locator("text=Export as Markdown")).to_be_visible()
