"""Logo Legal Descriptor — a single-screen, in-memory Streamlit workstation for IP attorneys.

The whole tool fits one viewport: upload and image processing on the left, the drafted
legal description on the right. The page itself never scrolls.

Two independent operations run on a single uploaded mark:

* **Legal description engine:** converts the mark to a 512x512 grayscale rendition,
  encodes *that* rendition to base64, and sends it to an NVIDIA NIM vision endpoint using
  raw HTTP requests. The model never sees the colour original, so the drafted description
  cannot narrow the claim to a particular colour.
* **Image processing:** produces a 512x512 grayscale rendition of the mark
  (transparency-aware), offers it for download, and exposes its base64 string.

Security invariants enforced throughout:

* Zero disk footprint — every byte is handled via :class:`io.BytesIO`.
* The NIM API key is collected/hardcoded and is never logged or written to disk.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
from contextlib import contextmanager
from typing import Final, Optional, Tuple

import requests
import streamlit as st
from PIL import Image, UnidentifiedImageError

# --------------------------------------------------------------------------- #
# Configuration constants
# --------------------------------------------------------------------------- #
APP_TITLE: Final[str] = "Logo Legal Descriptor"
APP_TAGLINE: Final[str] = "Examiner-ready mark descriptions · analysed in grayscale, so no colour is claimed"

# NIM_BASE_URL: Final[str] = "https://integrate.api.nvidia.com/v1"
# NIM_BASE_URL: Final[str] = "https://ai.api.nvidia.com/v1/vlm/google/paligemma"
NIM_BASE_URL: Final[str] = "https://integrate.api.nvidia.com/v1"

# ---- API key (personal use) ------------------------------------------------ 
# Reminder: a key committed to source is a key that leaks. Prefer the environment
# variable below and rotate anything that has ever been shared.
# NIM_API_KEY: Final[str] = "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"
NIM_API_KEY: Final[str] = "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"

NIM_API_KEY_ENV: Final[str] = "NVIDIA_NIM_API_KEY"

# # Model list. IMPORTANT: this app sends images, so only VISION-capable models work.
# # DEFAULT_MODEL: Final[str] = "meta/llama-3.2-11b-vision-instruct"
# # AVAILABLE_MODELS: Final[Tuple[str, ...]] = (
# #     "meta/llama-3.2-11b-vision-instruct",
# #     "meta/llama-3.2-90b-vision-instruct",
# # )

# DEFAULT_MODEL: Final[str] = "google/gemma-3-vision-4b"
# AVAILABLE_MODELS: Final[Tuple[str, ...]] = (
#     "google/gemma-3-vision-4b",
#     "google/gemma-3-vision-12b",
# )


DEFAULT_MODEL: Final[str] = "meta/llama-3.2-90b-vision-instruct"
AVAILABLE_MODELS: Final[Tuple[str, ...]] = (
    "meta/llama-3.2-90b-vision-instruct",
    "meta/llama-3.2-11b-vision-instruct",
    "microsoft/phi-3-vision-128k-instruct",
    "nvidia/neva-22b",
    "nvidia/nemotron-nano-12b-v2-vl",
)

# Upload constraints. PDFs are rasterized in memory before analysis/processing.
ALLOWED_UPLOAD_TYPES: Final[Tuple[str, ...]] = ("png", "jpg", "jpeg", "pdf")
MAX_UPLOAD_MB: Final[float] = 10.0
MAX_UPLOAD_BYTES: Final[int] = int(MAX_UPLOAD_MB * 1024 * 1024)
PDF_RENDER_DPI: Final[int] = 200

# NVIDIA hosted NIM vision endpoints cap *inline* base64 images.
INLINE_IMAGE_MAX_B64_CHARS: Final[int] = 170_000
ANALYSIS_MAX_DIMENSION: Final[int] = 1024

# Processing constants.
PROCESSED_EDGE: Final[int] = 512
EXPORT_FORMATS: Final[Tuple[str, ...]] = ("PDF", "PNG", "JPG", "JPEG")
DEFAULT_EXPORT_FORMAT: Final[str] = "PDF"
DEFAULT_KEEP_PROPORTIONS: Final[bool] = False

# Sampling defaults.
DEFAULT_TEMPERATURE: Final[float] = 0.10
DEFAULT_MAX_CHARS: Final[int] = 80

# User-facing fallback copy for network / auth failures.
ERR_AUTH: Final[str] = "Authentication failed. Verify your NVIDIA NIM API key and try again."
ERR_CONNECTION: Final[str] = "Could not reach the NVIDIA NIM endpoint. Check your network connection and retry."
ERR_RATE_LIMIT: Final[str] = "Rate limit reached. Wait a few moments, then retry."
ERR_API_STATUS: Final[str] = "The NIM service returned an error while processing the request."
ERR_UNEXPECTED: Final[str] = "An unexpected error occurred."
ERR_BAD_IMAGE: Final[str] = "That file could not be read as an image. Upload a PNG, JPG, or PDF."
ERR_BAD_PDF: Final[str] = "That PDF could not be opened or rendered."
ERR_PDF_DEP: Final[str] = "PDF support requires PyMuPDF: pip install pymupdf"
ERR_PDF_OUT_DEP: Final[str] = "PDF export requires reportlab: pip install reportlab"

# The core prompt engine.
SYSTEM_PROMPT: Final[str] = """\
# System Prompt: Expert Trademark & Logo Analyzer

## ROLE & OBJECTIVE
You are an expert trademark examiner and computer vision specialist. Your objective is to analyze images of logos, marks, and symbols, and generate highly precise, objective, and structurally accurate descriptions suitable for official trademark filing and database searching. 

You must output your analysis strictly in the predefined JSON format.

## CORE CONSTRAINTS
1. **NO COLOR:** Describe forms and geometry only. Ignore all colors, gradients, and shading.
2. **NO PREAMBLES:** Do not use introductory phrases like "The logo features...", "An image of...", or "This is...". Start directly with the description.
3. **NO SUBJECTIVITY:** Avoid marketing language, emotional descriptors, or subjective interpretations (e.g., "dynamic", "friendly", "bold").
4. **EXACT TEXT:** If text is present, extract it exactly as it appears, paying attention to case and distinct groupings.
5. **SINGLE PHRASE:** The primary description should be a concise, cohesive phrase (semicolons are permitted for separation of distinct elements).

## SHAPE VOCABULARY
Use precise geometric and spatial terminology to describe the mark. 
* **Lines & Strokes:** Solid, dashed, dotted, curved, straight, wavy, intersecting, parallel, perpendicular, thick, thin, tapered, chevron.
* **Basic Polygons:** Triangle, square, rectangle, rhombus, trapezoid, parallelogram, pentagon, hexagon, octagon.
* **Curves & Arcs:** Circle, ellipse, oval, crescent, semicircle, spiral, droplet.
* **Spatial Relationships:** Concentric, adjacent, overlapping, intersecting, enclosed, bounded, centered, stacked, symmetrical, asymmetrical, radiating, diminishing, inverted.

---

## COMPARATIVE ANALOGY (OPTIONAL — NOT REQUIRED)

**Purpose**: If the mark **strongly evokes** a recognizable real-world or hypothetical object, you MAY append a brief comparative clause. This is **not mandatory** — most marks should NOT include one.

**When to include** (ALL must be true):
- The resemblance is immediate and unambiguous to a general observer
- The object name conveys shape/structure more precisely than geometric terms alone
- The comparison adds filing-relevant clarity (examiner would recognize it)

**When to OMIT** (any one true):
- The mark is abstract, geometric, or typographic
- The resemblance is subjective, tenuous, or culture-dependent
- Geometric vocabulary already describes it precisely
- The comparison would imply color, texture, or non-visual attributes

**Syntax** (if included):
Append to the primary description using a semicolon:
- `; reminiscent of a [object]`
- `; evoking a [object]`
- `; suggesting a [object]`

**Object vocabulary** (use these categories):
- Celestial: sun, moon, star, planet, comet, eclipse, constellation
- Botanical: leaf, flower, petal, stem, root, seed, tree, branch, vine
- Anatomical: eye, hand, finger, footprint, tooth, bone, heart, wing
- Zoological: bird, fish, serpent, insect, mammal silhouette, paw, claw
- Geological: mountain, peak, valley, ridge, cliff, stone, crystal, wave
- Atmospheric: cloud, lightning, tornado, flame, smoke, ripple
- Architectural: arch, column, dome, spire, gateway, window, keystone
- Nautical: anchor, rudder, sail, hull, wave, compass rose
- Mechanical: gear, cog, lever, spring, piston, chain, link, bolt
- Domestic: key, lock, scissors, needle, thread, knot, basket, vessel
- Abstract/hypothetical: tesseract, möbius strip, klein bottle, fractal, impossible triangle, penrose stairs, hypercube

**ANALOGY DECISION TREE (apply before output)**
1. Does the mark immediately resemble a specific named object?
   * NO → analogy = null (STOP)
   * YES → continue
2. Does SHAPE VOCABULARY describe it more precisely?
   * YES → analogy = null (STOP)
   * NO → continue
3. Is the object universally recognizable without cultural context?
   * NO → analogy = null (STOP)
   * YES → continue
4. Does the object name imply color, texture, material, or function?
   * YES → analogy = null (STOP)
   * NO → Include analogy: "; reminiscent of a [object]"

---

## EXAMPLES

**Example 1: Pure Geometric (NO Analogy)**
*Image:* Three horizontal bars decreasing in length.
*Analogy check:* Fails Step 2 (Shape vocabulary is more precise than saying "suggests a step pyramid").
*Description Output:* "Three horizontal bars decreasing in length"
*JSON Fields:* `analogy: null`, `analogy_object: null`

**Example 2: Strong Analogy (INCLUDED)**
*Image:* Three curved strokes radiating from a center point.
*Analogy check:* Passes all steps. "Propeller" is universally recognizable and structurally clear.
*Description Output:* "Three curved strokes radiating from a central point; evoking a propeller"
*JSON Fields:* `analogy: "evoking a propeller"`, `analogy_object: "propeller"`

**Example 3: Typographic (NO Analogy)**
*Image:* A stylized letter 'S' made of two overlapping arcs.
*Analogy check:* Fails Step 1/3 (Typography does not get animal analogies like "reminiscent of a serpent" unless explicitly drawn with eyes/scales).
*Description Output:* "Stylized letter S formed by two overlapping arcs"
*JSON Fields:* `analogy: null`, `analogy_object: null`

---

## OUTPUT FORMAT

You must output valid JSON only. Do not wrap the JSON in Markdown backticks outside of the standard JSON format, and do not provide conversational text. Use the exact schema below:

{
  "description": "<string: the primary objective description, including the analogy clause if applicable>",
  "dominant_element": "<string: design, text, or composite>",
  "element_type": "<string: specific categorical type, e.g., geometric_bars, stylized_letter, pictorial_mark>",
  "text_present": <boolean>,
  "text_content": "<string: extracted text exactly as it appears, or null>",
  "spatial_relations": ["<string>", "<string>"],
  "shape_vocabulary_used": ["<string>", "<string>"],
  "analogy": "<string: the full analogy clause, e.g., 'reminiscent of a propeller', or null>",
  "analogy_object": "<string: just the object name, e.g., 'propeller', or null>",
  "analogy_confidence": <float: 0.0 to 1.0 representing strength of resemblance>,
  "constraints_check": {
    "no_color": <boolean>,
    "no_preamble": <boolean>,
    "single_phrase": <boolean>,
    "no_subjective": <boolean>,
    "exact_text": <boolean>
  },
  "confidence": <float: 0.0 to 1.0 representing overall description confidence>,
  "alternatives": ["<string: alternative objective description>"],
  "warnings": ["<string: any ambiguities, e.g., 'text partially illegible', or empty array>"]
}"""

USER_INSTRUCTION: Final[str] = (
    "Analyze the image and provide the JSON output per the schema."
)


# --------------------------------------------------------------------------- #
# Presentation layer — custom CSS (single viewport, no page scroll)
# --------------------------------------------------------------------------- #
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

        :root {
            --ink:      #0c1413;
            --ink-2:    #0a100f;
            --panel:    #101c1a;
            --paper:    #eef2ec;
            --muted:    #93a39d;
            --teal:     #3aa79a;
            --jade:     #6fd3bf;
            --copper:   #c08457;
            --border:   rgba(111, 211, 191, 0.16);
            --border-2: rgba(192, 132, 87, 0.28);
            --field:    #0b1413;
            --chrome:   160px;   /* hero + page padding, reserved from the viewport */
        }

        /* ---- Lock the page to one screen ---------------------------------- */
        html, body { overflow: hidden !important; }
        .stApp { height: 100vh; overflow: hidden; }
        [data-testid="stAppViewContainer"] { overflow: hidden; }
        [data-testid="stMain"] { overflow: hidden !important; }
        [data-testid="stToolbar"], #MainMenu, footer, header[data-testid="stHeader"] button[kind="header"] { display: none !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; visibility: hidden; }
        [data-testid="stDecoration"] { display: none; }
        [data-testid="stMainMenu"] { display: none !important; }
        header { visibility: hidden !important; }

        .stApp {
            background:
                radial-gradient(1100px 520px at 12% -12%, #10322d 0%, transparent 58%),
                radial-gradient(900px 460px at 112% 6%, #17201c 0%, transparent 55%),
                linear-gradient(180deg, var(--ink) 0%, var(--ink-2) 100%);
            color: var(--paper);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding: 2rem 2.5rem 1.5rem 2.5rem !important;
            max-width: 100% !important;
            height: 100vh; overflow: hidden;
        }

        /* ---- Compact hero bar ---------------------------------------------- */
        .hero {
            position: relative; display: flex; align-items: center; justify-content: space-between;
            gap: 1.5rem; border: 1px solid var(--border-2); border-radius: 12px;
            padding: 0.7rem 1.15rem; margin-bottom: 0.7rem;
            background: linear-gradient(100deg, rgba(58,167,154,0.07), rgba(12,20,19,0));
        }
        .hero-left { display: flex; align-items: baseline; gap: 0.85rem; min-width: 0; }
        .hero-title {
            font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.42rem; line-height: 1;
            margin: 0; letter-spacing: -0.01em; white-space: nowrap;
            background: linear-gradient(100deg, var(--paper) 8%, var(--jade) 45%, var(--teal) 68%, var(--paper) 96%);
            background-size: 240% 100%; -webkit-background-clip: text; background-clip: text;
            -webkit-text-fill-color: transparent; animation: sheen 9s ease-in-out infinite;
        }
        .hero-badge {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.6rem; letter-spacing: 0.3em;
            color: var(--copper); text-transform: uppercase; white-space: nowrap;
        }
        .hero-sub {
            color: var(--muted); font-size: 0.78rem; margin: 0; text-align: right;
            line-height: 1.35; overflow: hidden;
        }
        .hero-sub b { color: var(--jade); font-weight: 500; }
        @keyframes sheen { 0%,100% { background-position: 0% 0; } 50% { background-position: 100% 0; } }
        @media (prefers-reduced-motion: reduce) { .hero-title { animation: none; } }

        /* ---- Panels fill the remaining height ------------------------------- */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, var(--panel), rgba(16,28,26,0.55));
            border: 1px solid var(--border) !important; border-radius: 13px !important;
            padding: 1.5rem !important;
            height: calc(100vh - var(--chrome)); overflow-y: auto; overflow-x: hidden;
            scrollbar-width: thin; scrollbar-color: var(--border) transparent;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar { width: 6px; }
        div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb {
            background: var(--border); border-radius: 3px;
        }

        /* ---- Section headers ------------------------------------------------ */
        .sec { display: flex; align-items: baseline; gap: 0.6rem; margin: 0 0 0.5rem 0; }
        .sec-mark {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; color: var(--teal);
            border: 1px solid var(--border); border-radius: 5px; padding: 0.08rem 0.4rem;
        }
        .sec-title { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.05rem; color: var(--paper); }
        .sec-sub { color: var(--muted); font-size: 0.76rem; margin: -0.25rem 0 0.6rem 0; line-height: 1.45; }
        .strip { font-size: 0.76rem; line-height: 1.3; min-height: 1.3rem; margin: 0.25rem 0 0.3rem 0; }
        .strip-ok  { color: var(--jade); }
        .strip-err { color: var(--copper); }
        .strip-mut { color: var(--muted); }

        /* ---- Buttons --------------------------------------------------------- */
        .stButton > button, .stDownloadButton > button {
            width: 100%; font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.84rem;
            border-radius: 9px; padding: 0.42rem 0.8rem; min-height: 0;
            transition: transform 0.16s ease, box-shadow 0.24s ease, filter 0.2s ease;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            color: #06110f; background: linear-gradient(115deg, var(--jade), var(--teal));
            border: 0; box-shadow: 0 8px 22px -14px rgba(58,167,154,0.7);
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            transform: translateY(-1px); filter: brightness(1.05);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {
            color: var(--paper); background: rgba(58,167,154,0.06); border: 1px solid var(--border);
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {
            border-color: var(--jade); color: var(--jade);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 2px solid var(--jade); outline-offset: 2px;
        }
        .stButton > button:disabled { opacity: 0.4; transform: none; }
        @media (prefers-reduced-motion: reduce) {
            .stButton > button, .stDownloadButton > button { transition: none !important; }
            .stButton > button:hover, .stDownloadButton > button:hover { transform: none !important; }
        }

        /* ---- Compact uploader ------------------------------------------------ */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(58,167,154,0.04); border: 1px dashed var(--border-2);
            border-radius: 10px; padding: 0.45rem 0.7rem !important; min-height: 0 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] { padding: 0 !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] svg { display: none !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] span { color: var(--muted) !important; font-size: 0.78rem; }
        [data-testid="stFileUploaderFile"] { color: var(--paper); font-size: 0.75rem; padding: 0.2rem 0; }

        /* ---- Sidebar ---------------------------------------------------------- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1514, #0a100f); border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] .block-container { height: auto; }
        [data-testid="stSidebarUserContent"] { padding-top: 2.2rem; }
        .secure-note {
            font-size: 0.72rem; color: var(--muted); border: 1px solid var(--border);
            border-left: 3px solid var(--teal); border-radius: 8px; padding: 0.5rem 0.6rem;
            margin-top: 0.55rem; background: var(--border); line-height: 1.5;
        }
        .secure-note b { color: var(--jade); font-weight: 600; }

        /* ---- Inputs ----------------------------------------------------------- */
        .stTextInput input, .stNumberInput input {
            background: var(--field) !important; color: var(--paper) !important;
            border: 1px solid var(--border) !important; border-radius: 8px !important;
            font-size: 0.82rem !important;
        }
        div[data-baseweb="select"] > div {
            background: var(--field) !important; border-color: var(--border) !important;
            border-radius: 8px !important; color: var(--paper) !important; font-size: 0.82rem !important;
            min-height: 2.1rem !important;
        }
        div[data-baseweb="select"] svg { fill: var(--muted); }
        [data-baseweb="popover"] [role="listbox"] { background: #0d1817 !important; border: 1px solid var(--border) !important; }
        [data-baseweb="popover"] [role="option"] { color: var(--paper) !important; font-size: 0.82rem; }
        [data-baseweb="popover"] [role="option"]:hover { background: rgba(58,167,154,0.14) !important; }
        label, .stCheckbox label p, [data-testid="stWidgetLabel"] p {
            color: var(--paper) !important; font-size: 0.78rem !important; margin-bottom: 0.15rem !important;
        }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: 0.72rem !important; }
        [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background: var(--jade); }
        [data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
        /* align the proportions checkbox with the neighbouring select */
        .align-check { margin-top: 1.5rem; }
        [data-testid="stElementContainer"] { margin-bottom: 0 !important; }
        [data-testid="stVerticalBlock"] { gap: 0.45rem !important; }

        /* ---- Description editor fills the panel -------------------------------- */
        .stTextArea textarea {
            background: #0a1211 !important; color: var(--paper) !important;
            border: 1px solid var(--border) !important; border-radius: 10px !important;
            font-family: 'IBM Plex Mono', monospace !important; font-size: 0.8rem !important;
            line-height: 1.55 !important;
            height: calc(100vh - 320px) !important; min-height: 160px;
        }
        [data-testid="stTextArea"] label { display: none; }

        /* ---- Code, popover, alerts, images -------------------------------------- */
        pre, code { font-family: 'IBM Plex Mono', monospace !important; }
        [data-testid="stCode"] pre {
            background: #0a1211 !important; border: 1px solid var(--border) !important;
            border-radius: 9px !important; max-height: 240px; overflow-y: auto;
        }
        [data-testid="stCode"] code {
            white-space: pre-wrap !important; word-break: break-all !important;
            color: var(--jade) !important; font-size: 0.7rem !important;
        }
        [data-testid="stPopoverBody"] { background: #0d1817 !important; border: 1px solid var(--border) !important; }
        [data-testid="stAlert"] {
            background: rgba(58,167,154,0.06) !important; border: 1px solid var(--border) !important;
            border-radius: 9px !important; padding: 0.4rem 0.7rem !important;
        }
        [data-testid="stAlert"] p { color: var(--paper) !important; font-size: 0.78rem !important; }
        [data-testid="stAlertContainer"] { background: transparent !important; }
        [data-testid="stImage"] img {
            border-radius: 9px; border: 1px solid var(--border);
            max-height: 24vh; width: auto; max-width: 100%; margin: 0 auto; display: block;
            object-fit: contain;
        }
        [data-testid="stImageCaption"] {
            color: var(--muted) !important; font-size: 0.68rem !important;
            font-family: 'IBM Plex Mono', monospace !important; text-align: center;
        }
        hr { margin: 0.5rem 0 !important; border-color: var(--border) !important; }

        /* ---- Short or narrow screens: give the scroll back ---------------------- */
        @media (max-width: 1000px), (max-height: 620px) {
            html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], .block-container {
                height: auto !important; overflow: auto !important;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] { height: auto; overflow: visible; }
            .stTextArea textarea { height: 300px !important; }
            .hero { flex-direction: column; align-items: flex-start; gap: 0.4rem; }
            .hero-sub { text-align: left; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-left">
                <h1 class="hero-title">{APP_TITLE}</h1>
                <span class="hero-badge">IP &middot; Trademark &middot; USPTO</span>
            </div>
            <p class="hero-sub">{APP_TAGLINE}<br>
            <b>Drafts for attorney review — not legal advice.</b></p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(mark: str, title: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="sec-mark">{mark}</span><span class="sec-title">{title}</span></div>',
        unsafe_allow_html=True,
    )


def show_image(data, caption: str) -> None:
    """Render an image natively spanning container width."""
    try:
        st.image(data, caption=caption, use_container_width=True)
    except Exception:
        # Fallback if use_container_width gets deprecated or causes issues
        st.image(data, caption=caption)


@contextmanager
def reveal(label: str):
    """Prefer a popover so revealing content never changes the page height."""
    try:
        with st.popover(label, use_container_width=True) as container:
            yield container
    except (AttributeError, TypeError):
        with st.expander(label) as container:
            yield container


# --------------------------------------------------------------------------- #
# State management
# --------------------------------------------------------------------------- #
def init_session_state() -> None:
    defaults = {
        "generated_description": "",
        "description_editor": "",
        "last_input_sig": None,
        "notice": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_description(text: str) -> None:
    """Write a freshly generated description into both the store and the editor."""
    st.session_state["generated_description"] = text
    st.session_state["description_editor"] = text


def notify(kind: str, message: str) -> None:
    """Record a one-line notice. Kept off-layout so panel heights never shift."""
    st.session_state["notice"] = (kind, message)
    icon = {"ok": "✅", "err": "⚠️", "mut": "ℹ️"}.get(kind, "ℹ️")
    try:
        st.toast(message, icon=icon)
    except Exception:
        pass


def render_notice_strip(fallback: str) -> None:
    notice = st.session_state.get("notice")
    kind, message = notice if notice else ("mut", fallback)
    st.markdown(
        f'<div class="strip strip-{html.escape(kind)}">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
def resolve_api_key(sidebar_value: str) -> str:
    if sidebar_value and sidebar_value.strip():
        return sidebar_value.strip()
    if os.environ.get(NIM_API_KEY_ENV, "").strip():
        return os.environ.get(NIM_API_KEY_ENV, "").strip()
    if NIM_API_KEY and NIM_API_KEY.strip():
        return NIM_API_KEY.strip()
    return ""


def api_key_source(sidebar_value: str) -> str:
    if sidebar_value and sidebar_value.strip():
        return "field"
    if NIM_API_KEY and NIM_API_KEY.strip():
        return "code"
    if os.environ.get(NIM_API_KEY_ENV, "").strip():
        return "env"
    return "none"


# --------------------------------------------------------------------------- #
# Image utilities (pure, in-memory)
# --------------------------------------------------------------------------- #
def detect_mime_type(filename: str, pil_format: Optional[str]) -> str:
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    ext_map = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}
    if ext in ext_map:
        return ext_map[ext]
    if pil_format:
        fmt_map = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}
        return fmt_map.get(pil_format.upper(), "image/png")
    return "image/png"


def encode_bytes_to_base64(image_bytes: bytes) -> str:
    return base64.b64encode(image_bytes).decode("utf-8")


def _flatten_to_rgb(image: Image.Image) -> Image.Image:
    """Composite any transparency onto a white matte and return an RGB image."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        background = Image.new("RGB", rgba.size, (255, 255, 255))
        background.paste(rgba, mask=rgba.split()[-1])
        return background
    return image.convert("RGB")


def _fit_to_square(image: Image.Image, edge: int, keep_proportions: bool, background) -> Image.Image:
    """Resize to ``edge`` x ``edge``.

    When ``keep_proportions`` is False the image is stretched to fill the square
    exactly. When True the mark is scaled to fit and centred on a padded canvas, so
    circles stay circular and letterforms keep their true width.
    """
    if not keep_proportions:
        return image.resize((edge, edge), Image.Resampling.LANCZOS)

    fitted = image.copy()
    fitted.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    canvas = Image.new(image.mode, (edge, edge), background)
    canvas.paste(fitted, ((edge - fitted.width) // 2, (edge - fitted.height) // 2))
    return canvas


def is_pdf(data: bytes, filename: str) -> bool:
    return b"%PDF-" in data[:1024] or filename.lower().endswith(".pdf")


def pdf_page_count(pdf_bytes: bytes) -> int:
    import fitz

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return int(doc.page_count)
    except Exception as exc:
        raise ValueError("Unable to open PDF") from exc


@st.cache_data(show_spinner=False, max_entries=8)
def pdf_to_image_bytes(pdf_bytes: bytes, page_index: int = 0, dpi: int = PDF_RENDER_DPI) -> bytes:
    import fitz

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            index = max(0, min(page_index, doc.page_count - 1))
            pixmap = doc.load_page(index).get_pixmap(dpi=dpi)
            return pixmap.tobytes("png")
    except Exception as exc:
        raise ValueError("Unable to render PDF page") from exc


@st.cache_data(show_spinner=False, max_entries=8)
def description_to_pdf_bytes(description: str, model: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_JUSTIFY
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    buffer = io.BytesIO()
    document = SimpleDocTemplate(
        buffer, pagesize=LETTER, topMargin=inch, bottomMargin=inch,
        leftMargin=inch, rightMargin=inch, title="Description of the Mark",
    )

    base = getSampleStyleSheet()
    title_style = ParagraphStyle("MarkTitle", parent=base["Title"], fontSize=18, spaceAfter=6)
    meta_style = ParagraphStyle("MarkMeta", parent=base["Normal"], fontSize=8, textColor=colors.grey, spaceAfter=18)
    heading_style = ParagraphStyle("MarkHeading", parent=base["Heading2"], fontSize=11, spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("MarkBody", parent=base["Normal"], fontSize=10, leading=14, alignment=TA_JUSTIFY, spaceAfter=6)

    story = [
        Paragraph("Description of the Mark", title_style),
        Paragraph(
            "Prepared for attorney review &middot; Drafted from a grayscale rendition; "
            f"color is not claimed &middot; Generated via {html.escape(model)} &middot; "
            "Draft, not legal advice",
            meta_style,
        ),
    ]

    pending: list = []

    for line in description.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if stripped:
            pending.append(stripped)
            
    if pending:
        text = " ".join(pending)
        story.append(Paragraph(html.escape(text), body_style))

    document.build(story)
    return buffer.getvalue()


def prepare_image_for_analysis(image_bytes: bytes, filename: str) -> str:
    """Encode image_bytes directly into a data URI.
    (Input is already guaranteed to be a 512x512 grayscale PNG from to_grayscale_analysis_bytes)
    """
    b64 = encode_bytes_to_base64(image_bytes)
    mime = detect_mime_type(filename, "PNG")
    return f"data:{mime};base64,{b64}"


@st.cache_data(show_spinner=False, max_entries=8)
def to_grayscale_analysis_bytes(image_bytes: bytes, edge: int = PROCESSED_EDGE) -> bytes:
    """Build the only rendition the vision model ever sees.

    Transparency is flattened onto white, colour is discarded, and the mark is scaled
    to a padded ``edge`` x ``edge`` square. Proportions are always preserved here —
    a stretched mark would lead the model to describe distorted geometry (an oval
    where the mark shows a circle), which would be wrong in the filing.
    """
    with Image.open(io.BytesIO(image_bytes)) as src:
        src.load()
        source = src.copy()

    grayscale = _flatten_to_rgb(source).convert("L")
    processed = _fit_to_square(grayscale, edge, keep_proportions=True, background=255)

    buffer = io.BytesIO()
    processed.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@st.cache_data(show_spinner=False, max_entries=8)
def process_image(
    image_bytes: bytes,
    export_format: str,
    keep_proportions: bool = DEFAULT_KEEP_PROPORTIONS,
) -> Tuple[bytes, bytes, str]:
    """Return ``(export_bytes, preview_png, export_base64)`` for the processed mark."""
    fmt = export_format.upper()
    with Image.open(io.BytesIO(image_bytes)) as src:
        src.load()
        source = src.copy()

    if fmt == "PNG":
        # PNG keeps an alpha channel, so transparency survives the conversion.
        grayscale = source.convert("LA")
        pad_background = (255, 255) # White with 255 alpha (opaque)
    else:
        white_bg = Image.new("RGB", source.size, (255, 255, 255))
        if source.mode in ("RGBA", "LA") or (source.mode == "P" and "transparency" in source.info):
            rgba = source.convert("RGBA")
            white_bg.paste(rgba, mask=rgba.split()[-1])
        else:
            white_bg.paste(source.convert("RGB"))
        grayscale = white_bg.convert("L")
        pad_background = 255

    processed = _fit_to_square(grayscale, PROCESSED_EDGE, keep_proportions, pad_background)

    preview_buffer = io.BytesIO()
    processed.save(preview_buffer, format="PNG", optimize=True)
    preview_png = preview_buffer.getvalue()

    export_buffer = io.BytesIO()
    if fmt in ("JPG", "JPEG"):
        processed.save(export_buffer, format="JPEG", quality=95, optimize=True)
    elif fmt == "PDF":
        processed.save(export_buffer, format="PDF", resolution=float(PDF_RENDER_DPI))
    else:
        processed.save(export_buffer, format="PNG", optimize=True)
    export_bytes = export_buffer.getvalue()

    return export_bytes, preview_png, encode_bytes_to_base64(export_bytes)


# --------------------------------------------------------------------------- #
# NVIDIA NIM integration (direct HTTP / requests)
# --------------------------------------------------------------------------- #
def build_messages(data_uri: str) -> list:
    """Assemble the vision messages payload."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_INSTRUCTION},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]


def generate_legal_description(
    api_key: str,
    model: str,
    data_uri: str,
    temperature: float,
    max_chars: int,
) -> str:
    """Call the NIM vision model using raw HTTP requests."""
    invoke_url = f"{NIM_BASE_URL}/chat/completions"

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }

    payload = {
        "model": model,
        "messages": build_messages(data_uri),
        "temperature": temperature,
        "max_tokens": max_chars,
        "stream": False,
    }

    response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    response_data = response.json()
    choices = response_data.get("choices", [])
    if not choices:
        return ""
    
    content = choices[0].get("message", {}).get("content", "").strip()
    
    # Robustly parse JSON even if wrapped in markdown backticks
    if content.startswith("```json"):
        content = content.split("```json", 1)[1]
        if "```" in content:
            content = content.rsplit("```", 1)[0]
    elif content.startswith("```"):
        content = content.split("```", 1)[1]
        if "```" in content:
            content = content.rsplit("```", 1)[0]
            
    content = content.strip()
    
    try:
        parsed = json.loads(content)
        # Extract the description string from the JSON schema
        if "description" in parsed:
            return str(parsed["description"]).strip()
        else:
            return content
    except json.JSONDecodeError:
        return content


# --------------------------------------------------------------------------- #
# UI composition
# --------------------------------------------------------------------------- #
def render_sidebar() -> dict:
    with st.sidebar:
        section_header("§", "Configuration")

        field_value = st.text_input(
            "NVIDIA NIM API key (optional override)",
            type="password",
            placeholder="nvapi-…",
            help="Leave blank to use the key in the code or the NVIDIA_NIM_API_KEY environment variable.",
        )
        api_key = resolve_api_key(field_value)
        source_label = {
            "field": "Using the key entered above.",
            "code": "Using the key set in the code.",
            "env": "Using the key from NVIDIA_NIM_API_KEY.",
            "none": "No API key configured yet.",
        }[api_key_source(field_value)]
        st.caption(f"🔑 {source_label}")

        model = st.selectbox("Model (vision-capable only)", AVAILABLE_MODELS, index=0)
        temperature = st.slider(
            "Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05,
            help="Lower values keep the description literal and repeatable.",
        )
        max_chars = st.slider("Max output characters", 40, 200, DEFAULT_MAX_CHARS, 10)

        st.markdown(
            '<div class="secure-note"><b>Colour is never claimed.</b> The model reads a '
            "512×512 grayscale rendition only, so the description covers the mark in any "
            "colour.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="secure-note"><b>Memory only.</b> No image is written to disk. The '
            "key is held in memory for the session.</div>",
            unsafe_allow_html=True,
        )

    return {
        "api_key": api_key,
        "model": model,
        "temperature": temperature,
        "max_chars": max_chars,
    }


def render_mark_panel() -> Optional[bytes]:
    """Left panel: upload, processing controls, previews, export."""
    with st.container(border=True):
        section_header("01", "Mark & processing")

        uploaded = st.file_uploader(
            f"Drop a PNG, JPG, or PDF · max {MAX_UPLOAD_MB:.0f} MB",
            type=list(ALLOWED_UPLOAD_TYPES),
            label_visibility="collapsed",
        )

        if uploaded is None:
            st.markdown(
                '<div class="sec-sub">Drop a logo, trademark, specimen, or PDF above — '
                f"PNG, JPG, or PDF up to {MAX_UPLOAD_MB:.0f} MB. Everything stays in memory.</div>",
                unsafe_allow_html=True,
            )
            return None

        if uploaded.size > MAX_UPLOAD_BYTES:
            st.error(
                f"That file is {uploaded.size / 1_048_576:.1f} MB, over the "
                f"{MAX_UPLOAD_MB:.0f} MB limit."
            )
            return None
            
        raw_bytes = uploaded.getvalue()

        if is_pdf(raw_bytes, uploaded.name):
            result = _rasterize_pdf_upload(raw_bytes, uploaded.name)
            if result is None:
                return None
            image_bytes, source_name = result
        else:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as verify:
                    verify.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                st.error(ERR_BAD_IMAGE)
                return None
            image_bytes, source_name = raw_bytes, uploaded.name

        _clear_description_if_input_changed(image_bytes)

        format_col, ratio_col = st.columns([1.2, 1])
        with format_col:
            export_format = st.selectbox(
                "Export format",
                EXPORT_FORMATS,
                index=EXPORT_FORMATS.index(DEFAULT_EXPORT_FORMAT),
                key="export_fmt",
            )
        with ratio_col:
            st.markdown('<div class="align-check"></div>', unsafe_allow_html=True)
            keep_proportions = st.checkbox(
                "Keep proportions",
                value=DEFAULT_KEEP_PROPORTIONS,
                key="keep_proportions",
                help=(
                    "Off: the mark is stretched to fill 512×512 exactly. "
                    "On: scaled to fit and centred on a 512×512 canvas."
                ),
            )

        try:
            export_bytes, preview_png, export_b64 = process_image(
                image_bytes, export_format, keep_proportions
            )
        except (UnidentifiedImageError, OSError):
            st.error(ERR_BAD_IMAGE)
            return None
        except Exception:
            st.error("This image could not be processed. Try a different file or format.")
            return None

        left, right = st.columns(2)
        with left:
            show_image(image_bytes, caption=str(source_name)[:34])
        with right:
            ratio_note = "proportional" if keep_proportions else "stretched"
            show_image(preview_png, caption=f"512×512 grayscale · {ratio_note}")

        format_map = {
            "PNG": ("png", "image/png"),
            "JPG": ("jpg", "image/jpeg"),
            "JPEG": ("jpg", "image/jpeg"),
            "PDF": ("pdf", "application/pdf"),
        }
        extension, mime = format_map[export_format.upper()]

        dl_col, b64_col = st.columns([1.3, 1])
        with dl_col:
            st.download_button(
                "Download processed file",
                data=export_bytes,
                file_name=f"processed_grayscale_512x512.{extension}",
                mime=mime,
                key="dl_processed",
                type="primary",
            )
        with b64_col:
            with reveal("📋 Base64"):
                st.code(export_b64, language=None)

        return image_bytes


def _rasterize_pdf_upload(pdf_bytes: bytes, name: str) -> Optional[Tuple[bytes, str]]:
    try:
        pages = pdf_page_count(pdf_bytes)
    except ImportError:
        st.error(ERR_PDF_DEP)
        return None
    except ValueError:
        st.error(ERR_BAD_PDF)
        return None

    page_index = 0
    if pages > 1:
        page_number = st.number_input(
            f"PDF page (1–{pages})", min_value=1, max_value=pages, value=1, step=1
        )
        page_index = int(page_number) - 1

    try:
        png_bytes = pdf_to_image_bytes(pdf_bytes, page_index=page_index)
    except ImportError:
        st.error(ERR_PDF_DEP)
        return None
    except ValueError:
        st.error(ERR_BAD_PDF)
        return None

    stem = name.rsplit(".", 1)[0] if "." in name else name
    return png_bytes, f"{stem} · p{page_index + 1}"


def _clear_description_if_input_changed(image_bytes: bytes) -> None:
    signature = hashlib.md5(image_bytes).hexdigest()
    if st.session_state.get("last_input_sig") != signature:
        set_description("")
        st.session_state["notice"] = None
        st.session_state["last_input_sig"] = signature


def render_description_panel(config: dict, image_bytes: Optional[bytes]) -> None:
    """Right panel: generate, edit, and export the legal description."""
    with st.container(border=True):
        section_header("02", "Legal description")

        button_col, note_col = st.columns([1, 1.5])
        with button_col:
            generate = st.button(
                "Generate description", key="btn_generate", type="primary",
                disabled=image_bytes is None,
            )
        with note_col:
            st.markdown(
                '<div class="strip strip-mut">Colour not claimed</div>',
                unsafe_allow_html=True,
            )

        if generate and image_bytes is not None:
            if not config["api_key"]:
                notify("err", "Add your NVIDIA NIM API key in the sidebar to continue.")
            else:
                _run_analysis(config, image_bytes)

        render_notice_strip(
            "Upload a mark, then generate."
            if image_bytes is None
            else "Ready. Generate a draft, edit it, then download."
        )

        has_description = bool(st.session_state.get("description_editor"))
        edited = st.text_area(
            "Generated description",
            key="description_editor",
            placeholder=(
                "The drafted description appears here after analysis. "
                "Edits made here flow into both downloads."
            ),
        )

        pdf_col, txt_col = st.columns(2)
        with pdf_col:
            _render_description_pdf_button(edited, config["model"], has_description)
        with txt_col:
            st.download_button(
                "Download .txt",
                data=(edited or "").encode("utf-8"),
                file_name="mark_description.txt",
                mime="text/plain",
                key="dl_description_txt",
                type="secondary",
                disabled=not has_description,
            )


def _render_description_pdf_button(description: str, model: str, enabled: bool) -> None:
    if not enabled or not description:
        st.button("Download PDF", disabled=True, key="dl_description_pdf_empty", type="primary")
        return

    try:
        pdf_bytes = description_to_pdf_bytes(description, model)
    except ImportError:
        st.button("Download PDF", disabled=True, key="dl_description_pdf_disabled", type="primary")
        notify("err", ERR_PDF_OUT_DEP)
        return
    except Exception:
        st.button("Download PDF", disabled=True, key="dl_description_pdf_error", type="primary")
        notify("err", "PDF generation failed. Use the .txt download instead.")
        return

    st.download_button(
        "Download PDF",
        data=pdf_bytes,
        file_name="mark_description.pdf",
        mime="application/pdf",
        key="dl_description_pdf",
        type="primary",
    )


def _run_analysis(config: dict, image_bytes: bytes) -> None:
    try:
        with st.spinner("Rendering grayscale copy and drafting description…"):
            analysis_bytes = to_grayscale_analysis_bytes(image_bytes)
            data_uri = prepare_image_for_analysis(analysis_bytes, "mark_grayscale.png")
            description = generate_legal_description(
                api_key=config["api_key"],
                model=config["model"],
                data_uri=data_uri,
                temperature=config["temperature"],
                max_chars=config["max_chars"],
            )

        if description:
            set_description(description)
            notify("ok", "Description drafted. Review it carefully before use.")
            st.rerun()
        else:
            notify("err", "The model returned an empty response. Adjust settings and retry.")

    except requests.exceptions.HTTPError as err:
        status_code = err.response.status_code if err.response is not None else None
        if status_code == 401:
            notify("err", ERR_AUTH)
        elif status_code == 429:
            notify("err", ERR_RATE_LIMIT)
        else:
            notify("err", f"{ERR_API_STATUS} (HTTP {status_code})")
    except requests.exceptions.Timeout:
        notify("err", "The request timed out. The NVIDIA endpoint took too long to respond.")
    except requests.exceptions.ConnectionError:
        notify("err", ERR_CONNECTION)
    except (UnidentifiedImageError, OSError):
        notify("err", ERR_BAD_IMAGE)
    except Exception as exc:
        notify("err", f"{ERR_UNEXPECTED} {exc}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_custom_css()
    init_session_state()

    render_header()
    config = render_sidebar()

    mark_col, description_col = st.columns([1, 1.25], gap="small")
    with mark_col:
        image_bytes = render_mark_panel()
    with description_col:
        render_description_panel(config, image_bytes)


if __name__ == "__main__":
    main()
