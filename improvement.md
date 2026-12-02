# Improvement Plan: PDF export, microphone input, and UI layout

This plan fixes three user-visible problems in the Chainlit app: PDF download, mic input, and the layout. Each finding comes from reproducing the problem in the running app (Chainlit 2.11.1, fpdf2 2.9.0, groq 1.2.0, Windows, Python 3.13) with Playwright and Chromium. Code in this document was run against the cases listed in each section. Anything I could not verify is marked **Not verified**.

The previous roadmap (multi-agent pipeline, Redis, CRM sync, and so on) has been replaced. Most of it is already implemented, and the old text is in git history (`git show 03bfb71:improvement.md`).

Nothing in `app.py` or the agent code was changed. This document and two reference screenshots in `images/` are the only additions.

---

## 1. Summary

| # | Problem | Root cause (verified) | Fix | Effort |
|---|---------|-----------------------|-----|--------|
| 1 | PDF download "not working" | The exporter falls back to the built-in Helvetica font because `DejaVuSans.ttf` is only searched in `cwd` and a Linux path, so on Windows it is never found. Helvetica only supports Latin-1. Any of `“ ” ’ … → ≈ ✓ € ₹ ✅ ⚠ 日` raises `FPDFUnicodeEncodingException`, and `_handle_export` then silently sends a `.md` file instead. | Bundle the font in the repo, build the PDF from a function that cannot raise on text, and never swap formats silently. | ~1 h |
| 2 | Mic input "not working" | The audio path works end to end in a fake-mic browser test. The defects are around it: junk transcripts ("Bye.", ".") are routed as commands, silent or too-short clips are not rejected, chunks are consumed unordered, and the user never sees their transcript as their own message. | Add a clip gate, a junk filter, ordered chunk assembly, and echo the transcript as a user message. | ~1 h |
| 3 | UI layout | One `cl.Message` per section (repeated avatars), hard-wrapped prose at 88 columns, 5+ step rows per request, default theme, default Chainlit logo, stray config. | One `CustomElement` card layout, a theme, a custom CSS grid, a single progress step, starters, clean config. | ~3 h |

Fix 1 and fix 2 are independent of fix 3. Do them in order 1, 2, 3.

---

## 2. How I tested

- Started the app with `chainlit run app.py` and drove it with Playwright (Chromium, `--use-fake-device-for-media-stream`).
- Loaded `/demo`, clicked the PDF quick action, and fetched the generated file link.
- Recorded with the mic button, stopped, and read the resulting chat.
- Called the exporter directly with every character in the table in section 3.
- Called Groq Whisper directly with synthesized speech (Windows SAPI, 24 kHz mono) and with silence.
- Built the proposed layout in an isolated scratch Chainlit app on another port, loaded it at 1440 px (dark and light) and 390 px, clicked its buttons, and checked for horizontal overflow and console errors. All scratch files were deleted afterwards.

Reference screenshots of the proposed layout: `images/proposed_layout_desktop.png`, `images/proposed_layout_mobile.png`.

---

## 3. Fix 1: PDF export

### 3.1 What is actually wrong

The delivery path is fine. With the demo plan, the browser got `HTTP 200`, `application/pdf`, and a `download` event fired for `Stripe_Account_Plan.pdf`. The failure is in generating the file from real LLM output.

`export_plan_to_pdf` in `app.py` looks for `DejaVuSans.ttf` in `os.getcwd()` and `/usr/share/fonts/truetype/dejavu/`. Neither exists on Windows, so it uses Helvetica. I called it once per character:

| Character | Result |
|-----------|--------|
| `—` `–` `•` `£` `é` `×` `🚀` | works (sanitized or Latin-1) |
| `“` `’` `…` `→` `≈` `✓` `€` `₹` `✅` `⚠` `日` | **raises `FPDFUnicodeEncodingException`** |

LLM output contains curly quotes and `…` constantly. The exception is caught, and `_handle_export` posts a small warning and sends Markdown, so the user asked for a PDF and received a different file.

Other defects around it:

- No page numbers and no clickable source links in the PDF.
- `tests/test_pdf_export.py` imports `app`, which runs `validate_environment()` and can `SystemExit` at import time. Its test strings are also mojibake (`dYY�`).

For reference, the old exporter did handle a 200-character company name, a 300-character URL, dict values and `None` items without raising. Only the characters above are the crash.

### 3.2 The fix

**Step 1. Bundle the font** (DejaVu is freely redistributable). Copy it into the repo so the path never depends on the OS:

```powershell
New-Item -ItemType Directory -Force agent\export\fonts | Out-Null
$d = "<site-packages>\matplotlib\mpl-data\fonts\ttf"   # or download from dejavu-fonts.github.io
Copy-Item "$d\DejaVuSans.ttf", "$d\DejaVuSans-Bold.ttf" agent\export\fonts\
New-Item agent\export\__init__.py -ItemType File -Force | Out-Null
```

**Step 2. Create `agent/export/pdf.py`.** Verified against 10 hostile plans (every character above in one plan, dict items, dict values, `None` items, `<br>`, 40 000-character text over several pages, CJK company name, 200-character company name, empty sections, a plan with only a name) and against a stored plan from `account_plans.db`. All passed, and the emitted text and link annotations were checked with `pypdf`.

```python
"""agent/export/pdf.py - Unicode-safe PDF export for account plans.

Either returns real PDF bytes or raises PdfExportError with a message the UI can show.
"""
from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont  # installed as a dependency of fpdf2
from fpdf import FPDF
from fpdf.enums import XPos, YPos

logger = logging.getLogger("pdf_export")

_FONT_DIRS = (
    Path(__file__).resolve().parent / "fonts",   # bundled with the repo (preferred)
    Path("/usr/share/fonts/truetype/dejavu"),    # Debian / Docker: fonts-dejavu-core
)
_REGULAR, _BOLD = "DejaVuSans.ttf", "DejaVuSans-Bold.ttf"

SECTIONS = [
    ("Company Overview", "company_overview"),
    ("Financial Snapshot", "financial_snapshot"),
    ("Market Size (TAM)", "market_revenue"),
    ("Top Competitors", "competitors"),
    ("Key Executives", "key_executives"),
    ("Strategic Priorities", "strategic_priorities"),
    ("Pain Points", "pain_points"),
    ("Value Proposition", "value_proposition"),
    ("Action Plan", "action_plan"),
]
_CONF_RGB = {"HIGH": (0, 130, 60), "MEDIUM": (180, 120, 0), "LOW": (190, 40, 40)}

# Emoji/symbols DejaVu lacks, mapped to readable text instead of "?".
_REPLACE = {
    "\u2705": "[ok]", "\u274c": "[x]", "\u26a0": "(!)", "\ufe0f": "", "\u200d": "",
    "\U0001f7e2": "", "\U0001f7e1": "", "\U0001f534": "",
}
_LONG_TOKEN = re.compile(r"(\S{40})(?=\S)")  # lets multi_cell wrap very long URLs


class PdfExportError(RuntimeError):
    pass


def _find_fonts() -> tuple[Path, Path]:
    for d in _FONT_DIRS:
        if (d / _REGULAR).is_file() and (d / _BOLD).is_file():
            return d / _REGULAR, d / _BOLD
    raise PdfExportError(
        f"{_REGULAR}/{_BOLD} not found in: " + ", ".join(str(d) for d in _FONT_DIRS)
        + ". Copy them into agent/export/fonts/."
    )


@lru_cache(maxsize=1)
def _glyphs() -> frozenset[int]:
    return frozenset(TTFont(str(_find_fonts()[0])).getBestCmap().keys())


def pdf_safe(value: Any) -> str:
    """Coerce any plan value (str, dict, None, list item) to text the font can draw."""
    if isinstance(value, dict):
        value = " - ".join(str(v) for v in value.values() if v)
    text = str(value if value is not None else "").replace("<br>", "\n")
    for src, dst in _REPLACE.items():
        text = text.replace(src, dst)
    glyphs = _glyphs()
    text = "".join(c if c in "\n\t" or ord(c) in glyphs else "?" for c in text)
    return _LONG_TOKEN.sub(r"\1 ", text)


class _PlanPDF(FPDF):
    def footer(self) -> None:
        self.set_y(-12)
        self.set_font("DejaVu", "", 8)
        self.set_text_color(130, 130, 130)
        self.cell(0, 8, f"Page {self.page_no()}/{{nb}}", align="C")


def build_plan_pdf(plan: dict) -> bytes:
    try:
        regular, bold = _find_fonts()
        pdf = _PlanPDF()
        pdf.add_font("DejaVu", "", str(regular))
        pdf.add_font("DejaVu", "B", str(bold))
        pdf.set_margins(15, 15, 15)
        pdf.set_auto_page_break(True, 18)
        pdf.alias_nb_pages()
        pdf.add_page()

        def text(s: Any, h: float = 6) -> None:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, h, pdf_safe(s), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        # Header band
        pdf.set_fill_color(20, 20, 80)
        pdf.set_text_color(255, 255, 255)
        pdf.set_font("DejaVu", "B", 18)
        pdf.cell(0, 14, pdf_safe(f"Account Plan: {plan.get('company_name', 'Unknown')}")[:70],
                 fill=True, new_x=XPos.LMARGIN, new_y=YPos.NEXT, align="C")
        pdf.ln(2)
        pdf.set_text_color(60, 60, 60)
        pdf.set_font("DejaVu", "", 10)
        text(f"Sales goal: {plan.get('user_goal', 'General Research')}")
        pdf.ln(2)

        pdf.set_font("DejaVu", "", 9)
        pdf.set_text_color(160, 80, 0)
        for w in plan.get("data_warnings", []) or []:
            text(f"(!) {w}", 5)
        pdf.ln(2)

        conf_map = plan.get("data_confidence", {}) or {}
        for title, key in SECTIONS:
            value = plan.get(key)
            if not value or value == "Unknown":
                continue
            level = next((l for l in _CONF_RGB if str(conf_map.get(key, "")).upper().startswith(l)), "")

            pdf.set_fill_color(235, 235, 250)
            pdf.set_text_color(20, 20, 80)
            pdf.set_font("DejaVu", "B", 12)
            width = pdf.w - pdf.l_margin - pdf.r_margin
            pdf.cell(width - 30, 9, pdf_safe(title), fill=True)
            if level:
                pdf.set_text_color(*_CONF_RGB[level])
                pdf.set_font("DejaVu", "B", 9)
            pdf.cell(30, 9, level, fill=True, align="R", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
            pdf.ln(1)

            pdf.set_font("DejaVu", "", 10)
            pdf.set_text_color(40, 40, 40)
            for item in value if isinstance(value, list) else [value]:
                text(("\u2022 " if isinstance(value, list) else "") + pdf_safe(item), 6)
            pdf.ln(3)

        sources = plan.get("source_references", []) or []
        if sources:
            pdf.set_font("DejaVu", "B", 11)
            pdf.set_text_color(80, 80, 80)
            text("Sources", 8)
            pdf.set_font("DejaVu", "", 8)
            pdf.set_text_color(0, 70, 160)
            for i, src in enumerate(sources, 1):
                s = re.sub(r"^\[\d+\]\s*", "", str(src))
                url = re.search(r"https?://\S+", s)
                pdf.set_x(pdf.l_margin)
                pdf.multi_cell(0, 5, pdf_safe(f"[{i}] {s}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT,
                               link=url.group(0) if url else "")
        return bytes(pdf.output())
    except PdfExportError:
        raise
    except Exception as exc:  # fpdf2 raises many exception types
        logger.exception("PDF build failed")
        raise PdfExportError(f"PDF generation failed: {exc}") from exc
```

**Step 3. Stop the silent format swap in `app.py`.** Delete `sanitize_for_pdf` and `export_plan_to_pdf`, import the new builder, and replace the `want_pdf` block of `_handle_export`:

```python
from agent.export.pdf import build_plan_pdf, PdfExportError

# inside _handle_export, replacing the `if want_pdf:` block
if want_pdf:
    try:
        pdf_bytes = await asyncio.to_thread(build_plan_pdf, plan)   # CPU work off the event loop
    except PdfExportError as exc:
        await cl.Message(
            content=f"I couldn't build the PDF: {exc}\n\nThe Markdown export still works.",
            actions=[cl.Action(name="action_export_md", payload={}, label="Download Markdown instead")],
        ).send()
        return
    await cl.Message(
        content=f"PDF account plan for **{plan['company_name']}**. Click the file below to download it.",
        elements=[cl.File(name=f"{company_slug}_Account_Plan.pdf", content=pdf_bytes,
                          display="inline", mime="application/pdf")],
    ).send()
    return
```

The same change should apply to PPTX: today a PPTX failure is only logged and the code falls through to the Markdown export.

**Step 4. Dependencies and Docker.**

- `requirements.txt`: add `fonttools` (already installed as an `fpdf2` dependency, but now imported directly).
- `Dockerfile`: remove the `cp ... DejaVuSans.ttf ./DejaVuSans.ttf || true` line. The font now ships in the repo under `agent/export/fonts/`. `fonts-dejavu-core` stays as a fallback.

**Step 5. Replace `tests/test_pdf_export.py`** so it no longer imports `app` and has no mojibake:

```python
import pytest
from agent.export.pdf import build_plan_pdf

HOSTILE = "\u2014 \u201cq\u201d \u2019 \u2026 \u2192 \u2248 \u2713 \u20ac \u20b9 \u2705 \u26a0\ufe0f \U0001f680 \u65e5"

@pytest.mark.parametrize("patch", [
    {"company_overview": HOSTILE, "competitors": [HOSTILE]},
    {"competitors": [{"name": "Adyen", "differentiation": "EU"}]},
    {"competitors": [None, "x"]},
    {"company_overview": "https://example.com/" + "a" * 300},
    {"company_overview": "word " * 8000},
    {"company_name": "Soci\u00e9t\u00e9 \u65e5\u672c"},
])
def test_pdf_never_raises_on_odd_content(patch):
    plan = {"company_name": "Stripe", "user_goal": "g", "company_overview": "ok", **patch}
    assert build_plan_pdf(plan).startswith(b"%PDF")
```

**Acceptance:** load `/demo`, click PDF, and open the file. Repeat with a plan whose overview contains `“quoted” … → ₹`. The text must appear intact in the PDF, and no Markdown file may appear unless asked for.

---

## 4. Fix 2: Microphone input

### 4.1 What I found

I could not reproduce a hard failure of the mic transport:

- In headless Chromium with a fake microphone, clicking the mic button showed "Listening", clicking again sent 23 `audio_chunk` frames, the server transcribed them, and the chat showed `Heard: Bye.`
- Groq Whisper (`whisper-large-v3` and `whisper-large-v3-turbo`) transcribed real synthesized speech correctly: *"Research Stripe. I am pitching our fraud detection API."*

So the "mic not working" experience comes from defects around the audio path. Every one below was observed or read from the Chainlit 2.11.1 source:

| # | Defect | Evidence |
|---|--------|----------|
| a | Junk transcripts are sent to the intent router as commands. Silence or noise commonly yields `"Bye."`, `"."`, `"you"`. | Fake-mic run: `Heard: Bye.` then *"I'm not able to handle that request."* A 440 Hz tone transcribed as `" ."`. |
| b | No check for silence or very short clips, so a missed click or muted mic costs an LLM round trip and gives a confusing reply. | Code read. |
| c | Chunks arrive as independent `asyncio.create_task(on_audio_chunk(...))` calls (`chainlit/socket.py`), and `on_audio_end` runs immediately after. Order is not guaranteed and the last chunk can be missed. | Chainlit source. |
| d | The transcript is shown as a bot message (`Heard: ...`), not as the user's message, so the thread reads oddly and "edit and resend" is unavailable. | Screenshot and code. |
| e | `[meta] audio = true` in `.chainlit/config.toml` is not a Chainlit setting. The real switch is `[features.audio] enabled = true`, which is already set. | Removing the stray line left the mic button working. |

**Not verified (environment-specific causes on your machine).** Browsers only allow the mic on `https://` or `http://localhost`. If you open the app by LAN IP over plain `http`, or inside an `<iframe>` without `allow="microphone"`, the mic button is disabled or silently fails. Check in the browser console:

```js
window.isSecureContext   // must be true
(await navigator.permissions.query({name: "microphone"})).state  // must not be "denied"
```

If it is `false`, serve over HTTPS or use `localhost`. No code change fixes that.

### 4.2 The fix

**Step 1. Add `agent/voice.py`.** I ran these helpers against real speech, silence, quiet noise and a 0.1 s clip. Speech passed the gate (RMS about 2978) and transcribed correctly. Silence, quiet noise (RMS below 250) and the short clip were all rejected.

```python
"""agent/voice.py - clip validation and Whisper transcription."""
from __future__ import annotations

import array
import io
import math
import wave

SAMPLE_RATE = 24_000        # must equal [features.audio].sample_rate in .chainlit/config.toml
MIN_SECONDS = 0.6
MIN_RMS = 250               # int16 RMS below this is silence or room noise
JUNK = {"", ".", "you", "bye", "bye.", "thank you.", "thanks for watching!", "thanks for watching."}
PROMPT = "Enterprise sales research. Company names, account plan, competitors, pain points."


def pcm_to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def rms(pcm: bytes) -> float:
    s = array.array("h")
    s.frombytes(pcm[: len(pcm) // 2 * 2])
    return math.sqrt(sum(x * x for x in s) / len(s)) if s else 0.0


def check_clip(pcm: bytes) -> str | None:
    """Return a human-readable problem, or None if the clip is worth transcribing."""
    secs = len(pcm) / 2 / SAMPLE_RATE
    if secs < MIN_SECONDS:
        return f"The recording was too short ({secs:.1f}s). Hold the mic a little longer."
    if rms(pcm) < MIN_RMS:
        return "I couldn't hear anything. Check that the right microphone is selected and unmuted."
    return None


def transcribe(groq_client, pcm: bytes) -> str:
    """Blocking call: run it with asyncio.to_thread. Returns '' for junk transcripts."""
    r = groq_client.audio.transcriptions.create(
        file=("voice.wav", pcm_to_wav(pcm)),
        model="whisper-large-v3-turbo",
        response_format="json",
        language="en",
        temperature=0.0,
        prompt=PROMPT,
    )
    text = (r.text or "").strip()
    return "" if text.lower() in JUNK else text
```

**Step 2. Refactor `app.py`.** Move the body of `main()` (everything after the empty-input check) into `async def handle_text(agent, user_input)` so typed and spoken input share one path. Then replace the three audio handlers. **Not verified end to end:** the helper functions above were tested, the handler wiring below was written against the Chainlit 2.11.1 signatures (`cl.InputAudioChunk` has `isStart`, `mimeType`, `elapsedTime`, `data`) and was not run.

```python
from agent.voice import check_clip, transcribe

MAX_CHUNKS = 2000   # about 90 s at 24 kHz; stops a stuck mic from growing memory forever


@cl.on_audio_start
async def on_audio_start() -> bool:
    cl.user_session.set("audio_chunks", [])
    return True


@cl.on_audio_chunk
async def on_audio_chunk(chunk: cl.InputAudioChunk) -> None:
    chunks = cl.user_session.get("audio_chunks")
    if chunks is None:
        chunks = []
        cl.user_session.set("audio_chunks", chunks)
    if len(chunks) < MAX_CHUNKS:
        chunks.append((chunk.elapsedTime, chunk.data))


@cl.on_audio_end
async def on_audio_end() -> None:
    await asyncio.sleep(0.2)                                  # let in-flight chunk tasks finish
    chunks = sorted(cl.user_session.get("audio_chunks") or [], key=lambda c: c[0])  # stable sort
    cl.user_session.set("audio_chunks", [])
    pcm = b"".join(data for _, data in chunks)

    problem = check_clip(pcm)
    if problem:
        await cl.Message(content=problem).send()
        return

    agent = _get_session_agent()
    try:
        async with cl.Step(name="Transcribing", type="tool") as step:
            text = await asyncio.to_thread(transcribe, agent.llm.client, pcm)
            step.output = text or "(nothing recognised)"
    except Exception as exc:
        logger.exception("Transcription failed")
        await cl.Message(content=f"Transcription failed: {exc}. You can type your request instead.").send()
        return

    if not text:
        await cl.Message(content="I didn't catch that. Please try again, a bit closer to the mic.").send()
        return

    # Show the transcript as the user's own message (verified: renders as a user bubble).
    await cl.Message(content=text, type="user_message", author="You (voice)").send()
    await handle_text(agent, text)
```

Notes:

- `agent.llm.client` is the synchronous `Groq` client, so calling it through `asyncio.to_thread` is correct. (`agent.llm.async_client` also exists if you prefer to `await` directly.)
- The old rule that blocks exporting by voice ("please type the command") can stay; it lives in `handle_text` now.
- In `.chainlit/config.toml`, delete the stray `audio = true` line at the bottom.

**Acceptance:** record 1 second of silence and get "I couldn't hear anything" with no LLM call. Say "Research Stripe, I'm pitching fraud detection" and see it appear as your own message, followed by the research steps.

---

## 5. Fix 3: UI layout

### 5.1 What is wrong now

Your screenshots (`images/demo_homePage.png`, `images/account_plan.png`) show these causes:

| Symptom | Cause in the code |
|---------|-------------------|
| An avatar and a separate bubble for every section | `_stream_plan_progressively` sends one `cl.Message` per section, plus a header and a sources message, then a Quick Actions message and a suggestions message. That is about a dozen messages per plan. |
| Ragged prose with paragraph-sized gaps between short lines | `wrap_text()` hard-wraps at 88 characters and inserts breaks. It is the only code that does this, and the browser already wraps to the column width. |
| Confidence badge written as italic prose inside the heading | `#### Financial Snapshot 🟡 *MEDIUM confidence — derived from secondary sources (news, summaries)*` |
| Plan buttons lost among text, with exports shown as a tiny truncated file chip below the fold | `Quick Actions` is a separate message, and the file chip is about 200 px wide. |
| Several step rows per request | `_on_progress` opens a new `cl.Step` for each pipeline stage (plus the "Classifying intent..." step), and `cot = "full"` shows all of them. |
| Chainlit logo, default name "Assistant", generic look | No `public/` folder, no `theme.json`, no custom CSS. |
| Garbled Readme | `chainlit.md` contains broken characters (`dY�`, `�s�`). |
| Console warning on every page load | `accept = ["*/*"]` under `[features.spontaneous_file_upload]` is rejected by the browser. |

### 5.2 Target design

Screenshots: `images/proposed_layout_desktop.png`, `images/proposed_layout_mobile.png`.

- The plan is **one message containing one custom element**: a header card (company, goal, data notice, export buttons), then section cards in a two-column grid, then a sources card.
- Each card has an icon, a coloured HIGH / MEDIUM / LOW badge, and a refresh button where that makes sense.
- Wide sections (overview, value proposition, action plan) span both columns. On a phone, everything is one column.
- Research progress is one collapsible step that streams lines.
- A branded home screen with three starter prompts.

Tested at 1440 px (dark and light themes) and 390 px: two columns on desktop, one on mobile, no horizontal overflow, no console errors, long unbroken URLs wrap inside their card, the PDF button and the per-section refresh button fire their Python callbacks with the right payload (the Slides and Markdown buttons use the same mechanism but were not clicked), the progress step appears once, and a voice transcript renders as a user bubble.

### 5.3 Platform constraints I hit

These are not obvious from the docs, so they are worth knowing before you change the files:

1. **Responsive Tailwind classes do not work inside a custom element.** `md:grid-cols-2`, `md:col-span-2` and `lg:grid-cols-3` are absent from Chainlit's prebuilt CSS (I checked the shipped bundle). The grid therefore lives in `public/custom.css`, under our own class names.
2. **The layout needs no Chainlit internal class names.** The CSS below styles only our own `ap-*` classes, which keeps it independent of Chainlit upgrades.
3. **Starter icons must exist.** An icon path that returns 404 renders a broken image.
4. **The logo is displayed about 200 px wide.** Use a compact wordmark. A 520×120 image was cropped.
5. **On Windows, `Set-Content -Encoding utf8` writes a BOM**, which makes `config.toml` fail to parse (`tomli.TOMLDecodeError: Invalid statement`). Edit TOML with an editor that writes UTF-8 without BOM.

### 5.4 Files to add or change

**`.chainlit/config.toml`** (edit these lines):

```toml
[features.spontaneous_file_upload]
    enabled = true
    accept = ["application/pdf", "text/*", "image/*"]   # was ["*/*"], which triggers a browser warning

[UI]
name = "Account Planner"
layout = "wide"
default_sidebar_state = "hidden"
custom_css = "/public/custom.css"
# cot = "full" can stay: with one progress step there is nothing noisy to hide.

# DELETE the stray "audio = true" line at the bottom of the file.
```

**`public/theme.json`** (verified in dark and light):

```json
{
  "custom_fonts": [
    "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
  ],
  "variables": {
    "light": {
      "--font-sans": "'Inter', sans-serif",
      "--background": "220 20% 98%",
      "--foreground": "224 30% 12%",
      "--card": "0 0% 100%",
      "--card-foreground": "224 30% 12%",
      "--primary": "231 70% 45%",
      "--primary-foreground": "0 0% 100%",
      "--secondary": "220 25% 94%",
      "--muted": "220 20% 92%",
      "--muted-foreground": "220 10% 40%",
      "--accent": "231 60% 95%",
      "--accent-foreground": "231 70% 30%",
      "--border": "220 16% 88%",
      "--input": "220 16% 88%",
      "--ring": "231 70% 45%",
      "--radius": "0.75rem"
    },
    "dark": {
      "--font-sans": "'Inter', sans-serif",
      "--background": "224 24% 9%",
      "--foreground": "220 20% 94%",
      "--card": "224 22% 13%",
      "--card-foreground": "220 20% 94%",
      "--primary": "231 85% 68%",
      "--primary-foreground": "224 30% 8%",
      "--secondary": "224 18% 17%",
      "--muted": "224 16% 20%",
      "--muted-foreground": "220 10% 66%",
      "--accent": "231 35% 20%",
      "--accent-foreground": "231 90% 85%",
      "--border": "224 14% 22%",
      "--input": "224 14% 22%",
      "--ring": "231 85% 68%",
      "--radius": "0.75rem"
    }
  }
}
```

**`public/custom.css`:**

```css
/* Account-plan layout. Own class names on purpose: Chainlit's prebuilt Tailwind CSS
   ships no responsive variants (md:grid-cols-2 etc.), so the grid must live here. */
.ap-root    { width: 100%; max-width: 64rem; display: flex; flex-direction: column; gap: 1rem; }
.ap-grid    { display: grid; grid-template-columns: 1fr; gap: 1rem; }
.ap-span    { grid-column: 1 / -1; }
@media (min-width: 900px) { .ap-grid { grid-template-columns: 1fr 1fr; } }
.ap-list    { margin: 0; padding-left: 1.1rem; list-style: disc; display: flex; flex-direction: column; gap: .4rem; }
.ap-text    { line-height: 1.6; overflow-wrap: anywhere; }
.ap-bar     { display: flex; flex-wrap: wrap; gap: .5rem; }
.ap-links   { display: flex; flex-wrap: wrap; gap: .35rem 1.25rem; }
```

**`public/logo_dark.png` and `public/logo_light.png`:** a compact wordmark about 200×40 px, light-on-dark and dark-on-light. Chainlit serves them at `/logo?theme=dark|light`. Confirmed: adding these two files replaced the Chainlit logo on the home screen.

**`public/elements/AccountPlan.jsx`** (the custom element; only allowed imports are used, and `props`, `callAction` are globals injected by Chainlit):

```jsx
import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import { Button } from "@/components/ui/button"
import {
  Building2, Wallet, TrendingUp, Swords, Users, Target, AlertTriangle,
  Lightbulb, Rocket, FileDown, Presentation, FileText, RefreshCw, ExternalLink,
} from "lucide-react"

const ICONS = {
  company_overview: Building2, financial_snapshot: Wallet, market_revenue: TrendingUp,
  competitors: Swords, key_executives: Users, strategic_priorities: Target,
  pain_points: AlertTriangle, value_proposition: Lightbulb, action_plan: Rocket,
}
const LEVEL_STYLE = {
  HIGH: "border-green-500/50 text-green-600 dark:text-green-400",
  MEDIUM: "border-yellow-500/50 text-yellow-600 dark:text-yellow-400",
  LOW: "border-red-500/50 text-red-600 dark:text-red-400",
}
const REFRESHABLE = ["financial_snapshot", "competitors", "pain_points", "key_executives"]

function Section({ s }) {
  const Icon = ICONS[s.key] || FileText
  return (
    <Card className={s.wide ? "ap-span" : ""}>
      <CardHeader className="pb-2">
        <div className="flex items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2 text-base">
            <Icon className="h-4 w-4 text-primary" /> {s.title}
          </CardTitle>
          <div className="flex items-center gap-1">
            {s.level && (
              <Badge variant="outline" title={s.note || ""} className={LEVEL_STYLE[s.level] || ""}>
                {s.level}
              </Badge>
            )}
            {REFRESHABLE.includes(s.key) && (
              <Button variant="ghost" size="icon" className="h-7 w-7" title={`Refresh ${s.title}`}
                onClick={() => callAction({ name: "action_refresh_section", payload: { key: s.key } })}>
                <RefreshCw className="h-3.5 w-3.5" />
              </Button>
            )}
          </div>
        </div>
      </CardHeader>
      <CardContent className="text-sm">
        {Array.isArray(s.value)
          ? <ul className="ap-list">{s.value.map((v, i) => <li key={i} className="ap-text">{v}</li>)}</ul>
          : <p className="ap-text">{s.value}</p>}
      </CardContent>
    </Card>
  )
}

export default function AccountPlan() {
  return (
    <div className="ap-root">
      <Card>
        <CardContent className="pt-6 flex flex-col gap-3">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <div className="text-xs uppercase tracking-wide text-muted-foreground">Account plan</div>
              <h2 className="text-2xl font-semibold">{props.company}</h2>
              <p className="text-sm text-muted-foreground mt-1">
                <Target className="inline h-3.5 w-3.5 mr-1" />{props.goal}
              </p>
            </div>
            <div className="ap-bar">
              <Button size="sm" onClick={() => callAction({ name: "action_export_pdf", payload: {} })}>
                <FileDown className="h-4 w-4 mr-1" />PDF
              </Button>
              <Button size="sm" variant="secondary" onClick={() => callAction({ name: "action_export_pptx", payload: {} })}>
                <Presentation className="h-4 w-4 mr-1" />Slides
              </Button>
              <Button size="sm" variant="secondary" onClick={() => callAction({ name: "action_export_md", payload: {} })}>
                <FileText className="h-4 w-4 mr-1" />Markdown
              </Button>
            </div>
          </div>
          {(props.warnings || []).map((w, i) => (
            <div key={i} className="flex gap-2 rounded-md border border-yellow-500/40 bg-yellow-500/10 p-2 text-xs">
              <AlertTriangle className="h-4 w-4 shrink-0 text-yellow-500" /><span>{w}</span>
            </div>
          ))}
        </CardContent>
      </Card>

      <div className="ap-grid">
        {props.sections.map((s) => <Section key={s.key} s={s} />)}
      </div>

      {props.sources?.length > 0 && (
        <Card>
          <CardHeader className="pb-2"><CardTitle className="text-base">Sources</CardTitle></CardHeader>
          <CardContent className="ap-links text-sm">
            {props.sources.map((src, i) => (
              <a key={i} href={src.url} target="_blank" rel="noreferrer"
                 className="inline-flex items-center gap-1 text-primary hover:underline ap-text">
                <ExternalLink className="h-3 w-3" />{src.label}
              </a>
            ))}
          </CardContent>
        </Card>
      )}
    </div>
  )
}
```

**`app.py`: replace section-by-section rendering with one element.** This code ran in the scratch app against the demo plan.

```python
# (title, key, spans both columns)
PLAN_CARDS = [
    ("Company overview", "company_overview", True),
    ("Financial snapshot", "financial_snapshot", False),
    ("Market size (TAM)", "market_revenue", False),
    ("Competitors", "competitors", False),
    ("Key executives", "key_executives", False),
    ("Strategic priorities", "strategic_priorities", False),
    ("Pain points", "pain_points", False),
    ("Value proposition", "value_proposition", True),
    ("Action plan", "action_plan", True),
]

def plan_to_props(plan: dict) -> dict:
    conf = plan.get("data_confidence", {})
    sections = []
    for title, key, wide in PLAN_CARDS:
        val = plan.get(key)
        if not val or val == "Unknown":
            continue
        raw = conf.get(key, "")
        level = next((l for l in ("HIGH", "MEDIUM", "LOW") if raw.upper().startswith(l)), "")
        note = raw[raw.find("(") + 1: raw.rfind(")")] if "(" in raw else ""
        sections.append({"key": key, "title": title, "value": val, "wide": wide, "level": level, "note": note})
    return {
        "company": plan["company_name"],
        "goal": plan["user_goal"],
        "warnings": plan.get("data_warnings", []),
        "sections": sections,
        "sources": [{"label": u.split("//")[-1].split("/")[0], "url": u}
                    for u in plan.get("source_references", [])],
    }


async def send_plan(plan: dict) -> None:
    element = cl.CustomElement(name="AccountPlan", props=plan_to_props(plan), display="inline")
    await cl.Message(content="", elements=[element]).send()
```

Then, in `app.py`:

1. Replace every call to `_stream_plan_progressively(...)` with `await send_plan(agent.state.get_current_plan())`, and delete that function, `wrap_text`, and `_render_section_block`. Keep `format_plan_to_markdown` for the `.md` export but remove the `wrap_text` calls so the Markdown file is not hard-wrapped either.
2. Delete the "Quick Actions" `cl.Message` and the `action_refresh_pains` and `action_refresh_fin` callbacks. The buttons now live in the element, and `action_export_pdf`, `action_export_pptx` and `action_export_md` keep working unchanged (their names match what the JSX calls).
3. Add one callback for the per-section refresh icon:

```python
SECTION_PROMPTS = {
    "financial_snapshot": "Update financial snapshot",
    "competitors": "Update competitors",
    "pain_points": "Update pain points",
    "key_executives": "Update key executives",
}

@cl.action_callback("action_refresh_section")
async def on_refresh_section(action: cl.Action):
    await handle_text(_get_session_agent(), SECTION_PROMPTS[action.payload["key"]])
```

4. Replace the per-stage progress steps with one streaming step:

```python
async with cl.Step(name="Researching", type="tool") as step:
    async def _on_progress(label: str) -> None:
        await step.stream_token(f"- {label}\n")
    agent.set_progress_callback(_on_progress)
    result = await agent.process_user_input(user_input)
    step.output = "Done"
```

   This also removes the "Classifying intent..." step, and the progress lines now appear inside one collapsible row.

5. Replace the welcome message with starters. A starter without an icon is fine; do not point `icon` at a file that does not exist.

```python
@cl.set_starters
async def starters():
    return [
        cl.Starter(label="Research a company", message="Research Stripe - I'm pitching our fraud detection API"),
        cl.Starter(label="Compare two accounts", message="Compare Netflix vs Disney+"),
        cl.Starter(label="Load demo plan", message="/demo"),
    ]
```

   Remove the long welcome `cl.Message` from `on_chat_start` (keep the agent creation). The command cheat-sheet can move into `chainlit.md`.

**`chainlit.md`:** rewrite it as clean UTF-8 (the current file has broken characters, which is what shows in the Readme panel). Keep it short:

```markdown
# Eightfold AI Account Planner

Describe a company and your sales goal. The agent researches it and builds an account plan.

**Try:** `Research Stripe, I'm pitching our fraud detection API` or `Compare Netflix vs Disney+`

**Refresh a section:** `Update competitors`, `Regenerate pain points`

**Follow-ups:** `Who is the CFO?`, `What are their latest earnings?`

**Export:** use the PDF / Slides / Markdown buttons on the plan.

**Voice:** click the microphone, speak, click again. Needs HTTPS or localhost.
```

**E2E tests to update:** `tests/e2e/test_ui_exports.py` waits for the text `Quick Actions:`, which no longer exists. Wait for `text=Account plan` instead. `button:has-text('PDF')` still matches the new header button, and `text=Suggested next steps:` only if you keep that message.

### 5.5 Acceptance

- Load `/demo` at 1440 px and 390 px. One message, no repeated avatars, no horizontal scrollbar.
- Click PDF, Slides, Markdown and a refresh icon. Each triggers its callback.
- Toggle light and dark. All cards stay readable.
- Browser console shows no `Skipped "*/*"` warning.

---

## 6. Other issues I found while investigating

These are outside the three requests. I did not change them, but they affect the app.

| Issue | Detail | Suggested action |
|-------|--------|------------------|
| **LLM model ID** | The committed default `llama-3.3-70b-versatile` now returns `404 model does not exist` on Groq. Your uncommitted edit to `agent/llm/engine.py` sets `openai/gpt-oss-120B`. Both `...120B` and `...120b` work today. | Commit the change, use the lowercase ID, and update the stale class docstring ("Llama-3.3-70b-versatile"). |
| **Export triggers on ordinary words** | `main()` treats any message containing the substrings `save`, `slide`, `pdf` and so on as an export request. "Research a firm that helps teams save time" would trigger it. | Match whole words with a regex and only when the message is short, or let the intent router decide. |
| **Repeated database writes** | Loading `/demo` logged 14 identical `Saved plan 'Stripe' to SQLite` lines, because `update_section` saves on every key. | Add a batch method that sets all keys and saves once. |
| **Import-time `SystemExit`** | `app.py` calls `validate_environment()` at import, so any test importing `app` exits when keys are missing. | Move the check into `@cl.on_chat_start` or a `__main__` guard. Moving the exporters out of `app.py` (done above for PDF) already removes the main reason tests import it. |
| **Mojibake in tests** | `tests/test_pdf_export.py` contains corrupted characters (`dYY�`, `�?"`). | Rewritten in section 3.2 step 5. |
| **Windows encoding** | `.chainlit/config.toml` breaks if saved with a BOM. | Save as UTF-8 without BOM. |

---

## 7. Suggested order of work

1. **PDF** (section 3): add the font and `agent/export/pdf.py`, switch `_handle_export`, replace the test. Verify with a plan containing `“ ” … → ₹`.
2. **Voice** (section 4): add `agent/voice.py`, extract `handle_text`, replace the three handlers. Verify with silence and with a spoken sentence. If the mic still fails on your machine, run the two browser-console checks in section 4.1.
3. **Layout** (section 5): add `public/` files and the config edits, switch to `send_plan`, update the e2e locators.
4. Housekeeping from section 6.

Each step can be committed on its own.
