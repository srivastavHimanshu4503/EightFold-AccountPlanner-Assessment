"""
tests/e2e/conftest.py — Playwright test fixtures and Chainlit test server manager
"""
from __future__ import annotations

import os
import sys
import subprocess
import time
import socket
import pytest
import httpx
from playwright.sync_api import sync_playwright, Browser, Page


def get_free_port() -> int:
    """Finds an available TCP port for the test server."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def chainlit_server():
    """
    Session-scoped fixture that spins up a dedicated Chainlit server instance
    on a dynamic port and tears it down after test completion.
    """
    port = get_free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    cmd = [
        sys.executable,
        "-m",
        "chainlit",
        "run",
        "app.py",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--headless",
    ]
    log_file = open("chainlit_test_server.log", "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=log_file,
        env=env,
        text=True,
    )

    # Poll server health until ready (max 25 seconds)
    ready = False
    start_time = time.monotonic()
    while time.monotonic() - start_time < 25:
        try:
            resp = httpx.get(base_url, timeout=1.0)
            if resp.status_code == 200:
                ready = True
                break
        except Exception:
            time.sleep(0.4)

    if not ready:
        proc.kill()
        log_file.close()
        raise RuntimeError(f"Chainlit server failed to boot on {base_url}.")

    yield base_url

    # Teardown: terminate process cleanly
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    finally:
        try:
            log_file.close()
        except Exception:
            pass


@pytest.fixture(scope="session")
def playwright_instance():
    """Initializes Playwright runner."""
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="session")
def browser(playwright_instance) -> Browser:
    """Launches headless Chromium browser."""
    b = playwright_instance.chromium.launch(
        headless=True,
        args=["--no-sandbox", "--disable-gpu", "--disable-dev-shm-usage"],
    )
    yield b
    b.close()


@pytest.fixture
def page(browser: Browser, chainlit_server: str) -> Page:
    """Creates a new browser page pointing to the active Chainlit server."""
    context = browser.new_context(viewport={"width": 1280, "height": 800})
    p = context.new_page()
    p.goto(chainlit_server, wait_until="domcontentloaded")
    # Wait for the chat application interface to initialize
    p.wait_for_selector("textarea", timeout=15000)
    # Ensure welcome greeting has arrived so session is established
    p.wait_for_selector("text=Enterprise Research Agent", timeout=15000)
    yield p
    context.close()
