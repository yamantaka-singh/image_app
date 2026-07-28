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

NIM_BASE_URL: Final[str] = "https://integrate.api.nvidia.com/v1"

# ---- API key (personal use) ------------------------------------------------ #
# Reminder: a key committed to source is a key that leaks. Prefer the environment
# variable below and rotate anything that has ever been shared.
NIM_API_KEY: Final[str] = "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"
NIM_API_KEY_ENV: Final[str] = "NVIDIA_NIM_API_KEY"

# Model list. IMPORTANT: this app sends images, so only VISION-capable models work.
DEFAULT_MODEL: Final[str] = "meta/llama-3.2-90b-vision-instruct"
AVAILABLE_MODELS: Final[Tuple[str, ...]] = (
    "meta/llama-3.2-90b-vision-instruct",
    "meta/llama-3.2-11b-vision-instruct",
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
DEFAULT_MAX_TOKENS: Final[int] = 1200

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
SYSTEM_PROMPT: Final[str] = """You are a trademark description specialist. You produce \
objective, factual descriptions of marks that conform to United States Patent and \
Trademark Office (USPTO) conventions for the "description of the mark" statement.

You will be shown a single BLACK-AND-WHITE (grayscale) rendition of a trademark, logo, \
or trade dress. Analyze ONLY what is visually present. Do not infer brand identity, \
commercial impression, meaning, symbolism, or intent. Never invent, complete, or guess \
at elements. If any text or element is partially obscured or illegible, state that \
explicitly rather than guessing.

Respond using EXACTLY the following six numbered sections, each with its heading:

1. MARK TYPE
Classify the mark as exactly one of: "standard character mark" (wording only, no \
particular font, style, size, or color claimed); "design mark (special form)" \
(stylized wording, a logo/figure, or text whose styling is itself a feature); or \
"composite mark" (a combination of wording together with a separate design element). \
State the single best classification followed by a one-sentence factual basis.

2. LITERAL ELEMENTS
Transcribe every letter, word, numeral, and punctuation mark exactly as shown, \
preserving capitalization precisely (identify UPPERCASE, lowercase, Title Case, or \
Mixed Case). Note font characteristics factually (e.g., serif, sans-serif, bold weight, \
italic slant, monospaced, condensed). Do not correct perceived spelling. If a glyph is \
ambiguous, flag the ambiguity. If there are no literal elements, write exactly: \
"There are no literal elements."

3. GRAPHICAL / DESIGN ELEMENTS
Describe each non-textual component using precise geometric and artistic terms \
(e.g., circle, square, triangle, chevron, arc, concentric rings, stylized animal, \
abstract curvilinear form). Describe line weight, fills, negative space, and \
orientation factually. Enumerate multiple elements separately. If there are no design \
elements, write exactly: "There are no design elements."

4. COLOR CLAIM
You are viewing a black-and-white (grayscale) rendition of the mark. No color \
information is available to you, and no color is being claimed. You must NEVER name, \
infer, guess, or imply any color anywhere in your output — not "blue", "gold", "red", \
"green", "silver", or any other chromatic term, and not in any other section.

Reproduce the following statement verbatim as the body of this section, with no \
additions and no substitutions:
"The mark is shown in black and white; color is not claimed as a feature of the mark, \
and the drawing is not limited to any particular color. The mark may be displayed in \
any color or combination of colors."

Where tonal contrast distinguishes one element from another, you may describe it ONLY \
in neutral achromatic terms: light, medium, dark, solid fill, outline, shaded, \
gradient, negative space, or reversed-out. Never translate a tone into a color name.

5. SPATIAL COMPOSITION
Describe the relative arrangement of all elements using precise relational terms such \
as: superimposed upon, centered within, positioned above/below, to the left/right of, \
adjacent to, concentric with, encircling, overlapping, or aligned along a baseline. \
Describe the overall geometry of the composition.

6. FORMAL DESCRIPTION OF THE MARK
Provide a single self-contained paragraph beginning with "The mark consists of" that \
integrates the literal elements, design elements, and spatial arrangement into one \
USPTO-style description suitable for attorney review. Describe fills and contrast in \
achromatic terms only. The paragraph must end with this exact sentence: "Color is not \
claimed as a feature of the mark."

ABSOLUTE CONSTRAINTS:
- No color names anywhere in the output, in any section, under any circumstance.
- No marketing language or quality adjectives.
- No interpretation of meaning, symbolism, emotion, or commercial impression.
- No assumptions about the company, industry, product, or services.
- Describe only what is visually verifiable; when uncertain, say so.
Output plain text with the six numbered headings only."""

USER_INSTRUCTION: Final[str] = (
    "Analyze the attached grayscale rendition of the mark and produce the six-section "
    "USPTO-style description exactly as specified. Base every statement solely on what "
    "is visible. Color is not claimed as a feature of this mark, so do not name any "
    "color."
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
            --chrome:   118px;   /* hero + page padding, reserved from the viewport */
        }

        /* ---- Lock the page to one screen ---------------------------------- */
        html, body { overflow: hidden !important; }
        .stApp { height: 100vh; overflow: hidden; }
        [data-testid="stAppViewContainer"] { overflow: hidden; }
        [data-testid="stMain"] { overflow: hidden !important; }
        [data-testid="stToolbar"], #MainMenu, footer { display: none !important; }
        [data-testid="stHeader"] { background: transparent; height: 0; }
        [data-testid="stDecoration"] { display: none; }

        .stApp {
            background:
                radial-gradient(1100px 520px at 12% -12%, #10322d 0%, transparent 58%),
                radial-gradient(900px 460px at 112% 6%, #17201c 0%, transparent 55%),
                linear-gradient(180deg, var(--ink) 0%, var(--ink-2) 100%);
            color: var(--paper);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container {
            padding: 0.85rem 1.5rem 0.5rem 1.5rem !important;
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
            padding: 0.85rem 1.05rem !important;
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
            .stButton > button, .stDownloadButton > button { transition: none; }
            .stButton > button:hover, .stDownloadButton > button:hover { transform: none; }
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
            margin-top: 0.55rem; background: rgba(58,167,154,0.04); line-height: 1.5;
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
            height: calc(100vh - 278px) !important; min-height: 160px;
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
    """Render an image across Streamlit versions (``width`` vs ``use_container_width``)."""
    try:
        st.image(data, caption=caption, width="stretch")
    except TypeError:
        st.image(data, caption=caption, use_container_width=True)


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
    if NIM_API_KEY and NIM_API_KEY.strip():
        return NIM_API_KEY.strip()
    return os.environ.get(NIM_API_KEY_ENV, "").strip()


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
    return data[:5] == b"%PDF-" or filename.lower().endswith(".pdf")


def pdf_page_count(pdf_bytes: bytes) -> int:
    import fitz

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return int(doc.page_count)
    except Exception as exc:
        raise ValueError("Unable to open PDF") from exc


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

    heading_pattern = re.compile(r"^\d+\.\s+[A-Z0-9 /&-]+$")
    pending: list = []

    def flush() -> None:
        text = " ".join(part.strip() for part in pending if part.strip())
        if text:
            story.append(Paragraph(html.escape(text), body_style))
        pending.clear()

    for line in description.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if heading_pattern.match(stripped):
            flush()
            story.append(Paragraph(html.escape(stripped), heading_style))
        elif stripped == "":
            flush()
        else:
            pending.append(line)
    flush()

    document.build(story)
    return buffer.getvalue()


def prepare_image_for_analysis(
    image_bytes: bytes,
    filename: str,
    max_b64_chars: int = INLINE_IMAGE_MAX_B64_CHARS,
    max_dimension: int = ANALYSIS_MAX_DIMENSION,
) -> str:
    original_b64 = encode_bytes_to_base64(image_bytes)
    if len(original_b64) <= max_b64_chars:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            mime = detect_mime_type(filename, probe.format)
        return f"data:{mime};base64,{original_b64}"

    with Image.open(io.BytesIO(image_bytes)) as src:
        working = _flatten_to_rgb(src)

    dimension = max_dimension
    quality = 90
    while True:
        candidate = working.copy()
        candidate.thumbnail((dimension, dimension), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        candidate.save(buffer, format="JPEG", quality=quality, optimize=True)
        encoded = encode_bytes_to_base64(buffer.getvalue())
        if len(encoded) <= max_b64_chars or dimension <= 64:
            return f"data:image/jpeg;base64,{encoded}"
        if quality > 55:
            quality -= 15
        else:
            dimension = int(dimension * 0.75)
            quality = 80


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
        pad_background = (255, 0)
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
    max_tokens: int,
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
        "max_tokens": max_tokens,
        "stream": False,
    }

    response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    response_data = response.json()
    return response_data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()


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
        max_tokens = st.slider("Max output tokens", 256, 4096, DEFAULT_MAX_TOKENS, 64)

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
        "max_tokens": max_tokens,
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

        raw_bytes = uploaded.getvalue()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            st.error(
                f"That file is {len(raw_bytes) / 1_048_576:.1f} MB, over the "
                f"{MAX_UPLOAD_MB:.0f} MB limit."
            )
            return None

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
                '<div class="strip strip-mut">Six USPTO sections · colour not claimed</div>',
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
                "The six-section description appears here after analysis. "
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
                max_tokens=config["max_tokens"],
            )

        if description:
            set_description(description)
            notify("ok", "Description drafted. Review it carefully before use.")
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
    main()    "Objective, examiner-ready mark descriptions powered by NVIDIA NIM vision analysis. "
    "Analysis runs on a grayscale rendition, so no colour is claimed."
)

NIM_BASE_URL: Final[str] = "https://integrate.api.nvidia.com/v1"

# ---- API key (personal use) ------------------------------------------------ #
# Reminder: a key committed to source is a key that leaks. Prefer the environment
# variable below and rotate anything that has ever been shared.
NIM_API_KEY: Final[str] = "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"
NIM_API_KEY_ENV: Final[str] = "NVIDIA_NIM_API_KEY"

# Model list. IMPORTANT: this app sends images, so only VISION-capable models work.
DEFAULT_MODEL: Final[str] = "meta/llama-3.2-90b-vision-instruct"
AVAILABLE_MODELS: Final[Tuple[str, ...]] = (
    "meta/llama-3.2-90b-vision-instruct",
    "meta/llama-3.2-11b-vision-instruct",
)

# Upload constraints. PDFs are rasterized in memory before analysis/processing.
ALLOWED_UPLOAD_TYPES: Final[Tuple[str, ...]] = ("png", "jpg", "jpeg", "pdf")
MAX_UPLOAD_MB: Final[float] = 10.0
MAX_UPLOAD_BYTES: Final[int] = int(MAX_UPLOAD_MB * 1024 * 1024)
PDF_RENDER_DPI: Final[int] = 200

# NVIDIA hosted NIM vision endpoints cap *inline* base64 images.
INLINE_IMAGE_MAX_B64_CHARS: Final[int] = 170_000
ANALYSIS_MAX_DIMENSION: Final[int] = 1024

# Processing (Module C) constants.
PROCESSED_EDGE: Final[int] = 512
EXPORT_FORMATS: Final[Tuple[str, ...]] = ("PDF", "PNG", "JPG", "JPEG")
DEFAULT_EXPORT_FORMAT: Final[str] = "PDF"
DEFAULT_KEEP_PROPORTIONS: Final[bool] = False

# Sampling defaults.
DEFAULT_TEMPERATURE: Final[float] = 0.10
DEFAULT_MAX_TOKENS: Final[int] = 1200

# User-facing fallback copy for network / auth failures.
ERR_AUTH: Final[str] = "Authentication failed. Verify your NVIDIA NIM API key and try again."
ERR_CONNECTION: Final[str] = "Could not reach the NVIDIA NIM endpoint. Check your network connection and retry."
ERR_RATE_LIMIT: Final[str] = "Rate limit reached. Wait a few moments, then retry."
ERR_API_STATUS: Final[str] = "The NIM service returned an error while processing the request."
ERR_UNEXPECTED: Final[str] = "An unexpected error occurred."
ERR_BAD_IMAGE: Final[str] = "The uploaded file could not be read as a valid image. Upload a PNG, JPG, or PDF."
ERR_BAD_PDF: Final[str] = "The uploaded PDF could not be opened or rendered."
ERR_PDF_DEP: Final[str] = "PDF support requires PyMuPDF. Install it with: pip install pymupdf"
ERR_PDF_OUT_DEP: Final[str] = "PDF export requires reportlab. Install it with: pip install reportlab"

# The core prompt engine.
SYSTEM_PROMPT: Final[str] = """You are a trademark description specialist. You produce \
objective, factual descriptions of marks that conform to United States Patent and \
Trademark Office (USPTO) conventions for the "description of the mark" statement.

You will be shown a single BLACK-AND-WHITE (grayscale) rendition of a trademark, logo, \
or trade dress. Analyze ONLY what is visually present. Do not infer brand identity, \
commercial impression, meaning, symbolism, or intent. Never invent, complete, or guess \
at elements. If any text or element is partially obscured or illegible, state that \
explicitly rather than guessing.

Respond using EXACTLY the following six numbered sections, each with its heading:

1. MARK TYPE
Classify the mark as exactly one of: "standard character mark" (wording only, no \
particular font, style, size, or color claimed); "design mark (special form)" \
(stylized wording, a logo/figure, or text whose styling is itself a feature); or \
"composite mark" (a combination of wording together with a separate design element). \
State the single best classification followed by a one-sentence factual basis.

2. LITERAL ELEMENTS
Transcribe every letter, word, numeral, and punctuation mark exactly as shown, \
preserving capitalization precisely (identify UPPERCASE, lowercase, Title Case, or \
Mixed Case). Note font characteristics factually (e.g., serif, sans-serif, bold weight, \
italic slant, monospaced, condensed). Do not correct perceived spelling. If a glyph is \
ambiguous, flag the ambiguity. If there are no literal elements, write exactly: \
"There are no literal elements."

3. GRAPHICAL / DESIGN ELEMENTS
Describe each non-textual component using precise geometric and artistic terms \
(e.g., circle, square, triangle, chevron, arc, concentric rings, stylized animal, \
abstract curvilinear form). Describe line weight, fills, negative space, and \
orientation factually. Enumerate multiple elements separately. If there are no design \
elements, write exactly: "There are no design elements."

4. COLOR CLAIM
You are viewing a black-and-white (grayscale) rendition of the mark. No color \
information is available to you, and no color is being claimed. You must NEVER name, \
infer, guess, or imply any color anywhere in your output — not "blue", "gold", "red", \
"green", "silver", or any other chromatic term, and not in any other section.

Reproduce the following statement verbatim as the body of this section, with no \
additions and no substitutions:
"The mark is shown in black and white; color is not claimed as a feature of the mark, \
and the drawing is not limited to any particular color. The mark may be displayed in \
any color or combination of colors."

Where tonal contrast distinguishes one element from another, you may describe it ONLY \
in neutral achromatic terms: light, medium, dark, solid fill, outline, shaded, \
gradient, negative space, or reversed-out. Never translate a tone into a color name.

5. SPATIAL COMPOSITION
Describe the relative arrangement of all elements using precise relational terms such \
as: superimposed upon, centered within, positioned above/below, to the left/right of, \
adjacent to, concentric with, encircling, overlapping, or aligned along a baseline. \
Describe the overall geometry of the composition.

6. FORMAL DESCRIPTION OF THE MARK
Provide a single self-contained paragraph beginning with "The mark consists of" that \
integrates the literal elements, design elements, and spatial arrangement into one \
USPTO-style description suitable for attorney review. Describe fills and contrast in \
achromatic terms only. The paragraph must end with this exact sentence: "Color is not \
claimed as a feature of the mark."

ABSOLUTE CONSTRAINTS:
- No color names anywhere in the output, in any section, under any circumstance.
- No marketing language or quality adjectives.
- No interpretation of meaning, symbolism, emotion, or commercial impression.
- No assumptions about the company, industry, product, or services.
- Describe only what is visually verifiable; when uncertain, say so.
Output plain text with the six numbered headings only."""

USER_INSTRUCTION: Final[str] = (
    "Analyze the attached grayscale rendition of the mark and produce the six-section "
    "USPTO-style description exactly as specified. Base every statement solely on what "
    "is visible. Color is not claimed as a feature of this mark, so do not name any "
    "color."
)

# --------------------------------------------------------------------------- #
# Presentation layer — custom CSS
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
        }

        .stApp {
            background:
                radial-gradient(1100px 520px at 12% -12%, #10322d 0%, transparent 58%),
                radial-gradient(900px 460px at 112% 6%, #17201c 0%, transparent 55%),
                linear-gradient(180deg, var(--ink) 0%, var(--ink-2) 100%);
            color: var(--paper);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        .block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }

        /* ---- Hero -------------------------------------------------------- */
        .hero {
            position: relative;
            border: 1px solid var(--border-2);
            border-radius: 16px;
            padding: 2.1rem 2.3rem;
            margin-bottom: 1.6rem;
            background: linear-gradient(180deg, rgba(58,167,154,0.06), rgba(12,20,19,0.0));
            box-shadow: inset 0 0 0 1px rgba(111,211,191,0.06), 0 18px 48px -28px rgba(0,0,0,0.9);
            overflow: hidden;
        }
        .hero::before {
            content: ""; position: absolute; inset: 8px; border: 1px solid var(--border);
            border-radius: 11px; pointer-events: none;
        }
        .hero-badge {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.68rem; letter-spacing: 0.34em;
            color: var(--copper); text-transform: uppercase; margin-bottom: 0.65rem;
        }
        .hero-title {
            font-family: 'Fraunces', serif; font-weight: 600; font-size: 2.65rem; line-height: 1.02;
            margin: 0 0 0.5rem 0; letter-spacing: -0.01em;
            background: linear-gradient(100deg, var(--paper) 8%, var(--jade) 42%, var(--teal) 66%, var(--paper) 96%);
            background-size: 240% 100%; -webkit-background-clip: text; background-clip: text;
            -webkit-text-fill-color: transparent; animation: sheen 9s ease-in-out infinite;
        }
        .hero-sub { color: var(--muted); font-size: 1.02rem; margin: 0; max-width: 62ch; }
        @keyframes sheen { 0%,100% { background-position: 0% 0; } 50% { background-position: 100% 0; } }
        @media (prefers-reduced-motion: reduce) { .hero-title { animation: none; } }
        @media (max-width: 640px) {
            .hero { padding: 1.5rem 1.35rem; }
            .hero-title { font-size: 1.95rem; }
        }

        /* ---- Section headers --------------------------------------------- */
        .sec { display: flex; align-items: baseline; gap: 0.7rem; margin: 0.2rem 0 1rem 0; }
        .sec-mark {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.8rem;
            color: var(--teal); border: 1px solid var(--border); border-radius: 6px; padding: 0.12rem 0.5rem;
        }
        .sec-title { font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.32rem; color: var(--paper); }
        .sec-sub { color: var(--muted); font-size: 0.9rem; margin: -0.4rem 0 1.1rem 0; line-height: 1.5; }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, var(--panel), rgba(16,28,26,0.55));
            border: 1px solid var(--border) !important; border-radius: 14px !important;
            padding: 1.35rem 1.5rem !important; box-shadow: 0 16px 44px -30px rgba(0,0,0,0.85);
        }

        /* ---- Buttons ------------------------------------------------------ */
        .stButton > button, .stDownloadButton > button {
            width: 100%; font-family: 'Inter', sans-serif; font-weight: 600; letter-spacing: 0.01em;
            border-radius: 10px; padding: 0.62rem 1rem;
            transition: transform 0.16s ease, box-shadow 0.24s ease, filter 0.2s ease;
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
            color: #06110f; background: linear-gradient(115deg, var(--jade), var(--teal));
            border: 0; box-shadow: 0 8px 22px -12px rgba(58,167,154,0.7);
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            transform: translateY(-2px); filter: brightness(1.05);
            box-shadow: 0 14px 30px -12px rgba(111,211,191,0.75), 0 0 0 1px rgba(111,211,191,0.25);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"] {
            color: var(--paper); background: rgba(58,167,154,0.06);
            border: 1px solid var(--border);
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {
            border-color: var(--jade); color: var(--jade); background: rgba(58,167,154,0.12);
        }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 2px solid var(--jade); outline-offset: 2px;
        }
        .stButton > button:disabled { opacity: 0.45; transform: none; }
        @media (prefers-reduced-motion: reduce) {
            .stButton > button, .stDownloadButton > button { transition: none; }
            .stButton > button:hover, .stDownloadButton > button:hover { transform: none; }
        }

        /* ---- Uploader ------------------------------------------------------ */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(58,167,154,0.04); border: 1px dashed var(--border-2); border-radius: 12px;
        }
        [data-testid="stFileUploaderDropzoneInstructions"],
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small { color: var(--muted) !important; }
        [data-testid="stFileUploaderFile"] { color: var(--paper); }

        /* ---- Sidebar -------------------------------------------------------- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0b1514, #0a100f); border-right: 1px solid var(--border);
        }
        .secure-note {
            font-size: 0.78rem; color: var(--muted); border: 1px solid var(--border);
            border-left: 3px solid var(--teal); border-radius: 8px; padding: 0.6rem 0.75rem;
            margin-top: 0.6rem; background: rgba(58,167,154,0.04); line-height: 1.55;
        }

        /* ---- Inputs, selects, sliders --------------------------------------- */
        .stTextInput input, .stNumberInput input {
            background: var(--field) !important; color: var(--paper) !important;
            border: 1px solid var(--border) !important; border-radius: 9px !important;
        }
        div[data-baseweb="select"] > div {
            background: var(--field) !important; border-color: var(--border) !important;
            border-radius: 9px !important; color: var(--paper) !important;
        }
        div[data-baseweb="select"] svg { fill: var(--muted); }
        [data-baseweb="popover"] [role="listbox"] {
            background: #0d1817 !important; border: 1px solid var(--border) !important;
        }
        [data-baseweb="popover"] [role="option"] { color: var(--paper) !important; }
        [data-baseweb="popover"] [role="option"]:hover { background: rgba(58,167,154,0.14) !important; }
        label, .stCheckbox label p, [data-testid="stWidgetLabel"] p {
            color: var(--paper) !important; font-size: 0.88rem !important;
        }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
        [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] { background: var(--jade); }
        [data-testid="stSlider"] [data-testid="stTickBar"] { background: transparent; }

        /* ---- Tabs ------------------------------------------------------------ */
        .stTabs [data-baseweb="tab-list"] { gap: 0.4rem; border-bottom: 1px solid var(--border); }
        .stTabs [data-baseweb="tab"] {
            font-family: 'Inter', sans-serif; font-weight: 600; color: var(--muted);
            border-radius: 9px 9px 0 0; padding: 0.35rem 0.9rem;
        }
        .stTabs [aria-selected="true"] { color: var(--paper) !important; background: rgba(58,167,154,0.10); }
        .stTabs [data-baseweb="tab-highlight"] { background: var(--jade); }

        /* ---- Text area, code, expander --------------------------------------- */
        .stTextArea textarea {
            background: #0a1211 !important; color: var(--paper) !important;
            border: 1px solid var(--border) !important; border-radius: 10px !important;
            font-family: 'IBM Plex Mono', monospace !important; font-size: 0.86rem !important;
            line-height: 1.6 !important;
        }
        pre, code { font-family: 'IBM Plex Mono', monospace !important; }
        [data-testid="stCode"] pre {
            background: #0a1211 !important; border: 1px solid var(--border) !important;
            border-radius: 10px !important; max-height: 260px; overflow-y: auto;
        }
        [data-testid="stCode"] code {
            white-space: pre-wrap !important; word-break: break-all !important;
            color: var(--jade) !important; font-size: 0.76rem !important;
        }
        [data-testid="stExpander"] {
            border: 1px solid var(--border) !important; border-radius: 10px !important;
            background: rgba(58,167,154,0.03);
        }
        [data-testid="stExpander"] summary { color: var(--paper) !important; }

        /* ---- Alerts, status, images ------------------------------------------ */
        [data-testid="stAlert"] {
            background: rgba(58,167,154,0.06) !important; border: 1px solid var(--border) !important;
            border-radius: 10px !important; color: var(--paper) !important;
        }
        [data-testid="stAlert"] p { color: var(--paper) !important; }
        [data-testid="stAlertContainer"] { background: transparent !important; }
        [data-testid="stImageCaption"] {
            color: var(--muted) !important; font-size: 0.78rem !important;
            font-family: 'IBM Plex Mono', monospace !important;
        }
        [data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--border); }
        details[data-testid="stStatusWidget"] { border-radius: 10px !important; }

        hr { border-color: var(--border) !important; }
        .foot { color: var(--muted); font-size: 0.8rem; text-align: center; margin-top: 2rem; line-height: 1.6; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-badge">IP &nbsp;&middot;&nbsp; Trademark &nbsp;&middot;&nbsp; USPTO</div>
            <h1 class="hero-title">{APP_TITLE}</h1>
            <p class="hero-sub">{APP_TAGLINE}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(mark: str, title: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="sec-mark">{mark}</span><span class="sec-title">{title}</span></div>',
        unsafe_allow_html=True,
    )


def show_image(data, caption: str, stretch: bool = True) -> None:
    """Render an image across Streamlit versions (``width`` vs ``use_container_width``)."""
    try:
        st.image(data, caption=caption, width="stretch" if stretch else None)
    except TypeError:
        st.image(data, caption=caption, use_container_width=stretch)


# --------------------------------------------------------------------------- #
# State management
# --------------------------------------------------------------------------- #
def init_session_state() -> None:
    defaults = {
        "generated_description": "",
        "description_editor": "",
        "last_input_sig": None,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def set_description(text: str) -> None:
    """Write a freshly generated description into both the store and the editor."""
    st.session_state["generated_description"] = text
    st.session_state["description_editor"] = text


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
def resolve_api_key(sidebar_value: str) -> str:
    if sidebar_value and sidebar_value.strip():
        return sidebar_value.strip()
    if NIM_API_KEY and NIM_API_KEY.strip():
        return NIM_API_KEY.strip()
    return os.environ.get(NIM_API_KEY_ENV, "").strip()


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
    return data[:5] == b"%PDF-" or filename.lower().endswith(".pdf")


def pdf_page_count(pdf_bytes: bytes) -> int:
    import fitz

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            return int(doc.page_count)
    except Exception as exc:
        raise ValueError("Unable to open PDF") from exc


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

    heading_pattern = re.compile(r"^\d+\.\s+[A-Z0-9 /&-]+$")
    pending: list = []

    def flush() -> None:
        text = " ".join(part.strip() for part in pending if part.strip())
        if text:
            story.append(Paragraph(html.escape(text), body_style))
        pending.clear()

    for line in description.replace("\r\n", "\n").split("\n"):
        stripped = line.strip()
        if heading_pattern.match(stripped):
            flush()
            story.append(Paragraph(html.escape(stripped), heading_style))
        elif stripped == "":
            flush()
        else:
            pending.append(line)
    flush()

    document.build(story)
    return buffer.getvalue()


def prepare_image_for_analysis(
    image_bytes: bytes,
    filename: str,
    max_b64_chars: int = INLINE_IMAGE_MAX_B64_CHARS,
    max_dimension: int = ANALYSIS_MAX_DIMENSION,
) -> str:
    original_b64 = encode_bytes_to_base64(image_bytes)
    if len(original_b64) <= max_b64_chars:
        with Image.open(io.BytesIO(image_bytes)) as probe:
            mime = detect_mime_type(filename, probe.format)
        return f"data:{mime};base64,{original_b64}"

    with Image.open(io.BytesIO(image_bytes)) as src:
        working = _flatten_to_rgb(src)

    dimension = max_dimension
    quality = 90
    while True:
        candidate = working.copy()
        candidate.thumbnail((dimension, dimension), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        candidate.save(buffer, format="JPEG", quality=quality, optimize=True)
        encoded = encode_bytes_to_base64(buffer.getvalue())
        if len(encoded) <= max_b64_chars or dimension <= 64:
            return f"data:image/jpeg;base64,{encoded}"
        if quality > 55:
            quality -= 15
        else:
            dimension = int(dimension * 0.75)
            quality = 80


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
        pad_background = (255, 0)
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
    max_tokens: int,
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
        "max_tokens": max_tokens,
        "stream": False,
    }

    response = requests.post(invoke_url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()

    response_data = response.json()
    return response_data.get("choices", [{}])[0].get("message", {}).get("content", "").strip()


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
        source = api_key_source(field_value)
        source_label = {
            "field": "Using the key entered above.",
            "code": "Using the key set in the code.",
            "env": "Using the key from NVIDIA_NIM_API_KEY.",
            "none": "No API key configured — add one above, in the code, or in the environment.",
        }[source]
        st.caption(f"🔑 {source_label}")

        st.divider()

        model = st.selectbox("Model (vision-capable only)", AVAILABLE_MODELS, index=0)
        temperature = st.slider(
            "Temperature", 0.0, 1.0, DEFAULT_TEMPERATURE, 0.05,
            help="Lower values keep the description literal and repeatable.",
        )
        max_tokens = st.slider("Max output tokens", 256, 4096, DEFAULT_MAX_TOKENS, 64)

        st.markdown(
            '<div class="secure-note"><strong>Colour is never claimed.</strong> The model '
            "analyses a 512×512 grayscale rendition only, so the drafted description "
            "covers the mark in any colour.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="secure-note">Marks are processed only in volatile memory — no '
            "image is written to disk. The key is held in memory for the session.</div>",
            unsafe_allow_html=True,
        )

    return {
        "api_key": api_key,
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }


def render_uploader() -> Tuple[Optional[bytes], Optional[str]]:
    with st.container(border=True):
        section_header("01", "Upload mark")
        st.markdown(
            f'<div class="sec-sub">PNG, JPG, or PDF · up to {MAX_UPLOAD_MB:.0f} MB · processed in memory only.</div>',
            unsafe_allow_html=True,
        )
        uploaded = st.file_uploader(
            "Drag a logo, trademark, specimen, or PDF",
            type=list(ALLOWED_UPLOAD_TYPES),
            label_visibility="collapsed",
        )

        if uploaded is None:
            return None, None

        raw_bytes = uploaded.getvalue()

        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            st.error(
                f"That file is {len(raw_bytes) / 1_048_576:.1f} MB, over the "
                f"{MAX_UPLOAD_MB:.0f} MB limit. Upload a smaller file."
            )
            return None, None

        if is_pdf(raw_bytes, uploaded.name):
            result = _rasterize_pdf_upload(raw_bytes, uploaded.name)
            if result is None:
                return None, None
            image_bytes, source_name = result
        else:
            try:
                with Image.open(io.BytesIO(raw_bytes)) as verify:
                    verify.verify()
            except (UnidentifiedImageError, OSError, ValueError):
                st.error(ERR_BAD_IMAGE)
                return None, None
            image_bytes, source_name = raw_bytes, uploaded.name

        _clear_description_if_input_changed(image_bytes)

        preview_col, meta_col = st.columns([1, 2])
        with preview_col:
            show_image(image_bytes, caption=source_name)
        with meta_col:
            try:
                with Image.open(io.BytesIO(image_bytes)) as probe:
                    dimensions = f"{probe.width} × {probe.height} px"
                    mode = probe.mode
            except (UnidentifiedImageError, OSError):
                dimensions, mode = "unknown", "unknown"
            st.markdown(
                f'<div class="sec-sub">Source: {html.escape(str(source_name))}<br>'
                f"Dimensions: {dimensions} · mode {mode}<br>"
                f"Size: {len(image_bytes) / 1024:.0f} KB<br><br>"
                "The colour original is used for the image exports below. The legal "
                "description is drafted from a grayscale rendition so that no colour "
                "is claimed.</div>",
                unsafe_allow_html=True,
            )

        return image_bytes, source_name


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
            f"PDF page to analyse (1–{pages})", min_value=1, max_value=pages, value=1, step=1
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
    return png_bytes, f"{stem} · page {page_index + 1}"


def _clear_description_if_input_changed(image_bytes: bytes) -> None:
    signature = hashlib.md5(image_bytes).hexdigest()
    if st.session_state.get("last_input_sig") != signature:
        set_description("")
        st.session_state["last_input_sig"] = signature


def render_analysis_module(config: dict, image_bytes: Optional[bytes]) -> None:
    with st.container(border=True):
        section_header("B", "Legal description engine")
        st.markdown(
            '<div class="sec-sub">Drafts an objective, six-part USPTO-style description '
            "from a 512×512 grayscale rendition of the mark. Because the model never sees "
            "colour, the description states that colour is not claimed — keeping the mark "
            "protected in any colour or combination of colours.</div>",
            unsafe_allow_html=True,
        )

        if image_bytes is not None:
            with st.expander("What the model sees"):
                preview_col, note_col = st.columns([1, 2])
                with preview_col:
                    try:
                        show_image(
                            to_grayscale_analysis_bytes(image_bytes),
                            caption="Model input · 512×512 grayscale",
                        )
                    except (UnidentifiedImageError, OSError):
                        st.error(ERR_BAD_IMAGE)
                with note_col:
                    st.markdown(
                        '<div class="sec-sub">Proportions are preserved for analysis so the '
                        "model reports true geometry. Check this rendition before relying on "
                        "the element list: desaturation can merge two differently coloured "
                        "areas of similar tone into one shape.</div>",
                        unsafe_allow_html=True,
                    )

        generate = st.button(
            "Generate legal description", key="btn_generate", type="primary",
            disabled=image_bytes is None,
        )

        if generate:
            if not config["api_key"]:
                st.warning("Add your NVIDIA NIM API key in the sidebar to continue.")
            elif image_bytes is None:
                st.warning("Upload a valid mark image before generating a description.")
            else:
                _run_analysis(config, image_bytes)

        if image_bytes is None:
            st.info("Upload a mark to enable analysis.")
            return

        description = st.session_state.get("description_editor", "")
        if description:
            edited = st.text_area(
                "Generated description — edit before you file",
                key="description_editor",
                height=440,
            )
            pdf_col, txt_col = st.columns(2)
            with pdf_col:
                _render_description_pdf_button(edited, config["model"])
            with txt_col:
                st.download_button(
                    "Download as .txt",
                    data=edited.encode("utf-8"),
                    file_name="mark_description.txt",
                    mime="text/plain",
                    key="dl_description_txt",
                    type="secondary",
                )
            st.caption("Edits made above are included in both downloads.")
        else:
            st.info("The drafted description will appear here after analysis.")


def _render_description_pdf_button(description: str, model: str) -> None:
    try:
        pdf_bytes = description_to_pdf_bytes(description, model)
    except ImportError:
        st.button("Download as PDF", disabled=True, key="dl_description_pdf_disabled")
        st.caption(ERR_PDF_OUT_DEP)
        return
    except Exception:
        st.button("Download as PDF", disabled=True, key="dl_description_pdf_error")
        st.caption("PDF generation failed. Use the .txt download instead.")
        return

    st.download_button(
        "Download as PDF",
        data=pdf_bytes,
        file_name="mark_description.pdf",
        mime="application/pdf",
        key="dl_description_pdf",
        type="primary",
    )


def _run_analysis(config: dict, image_bytes: bytes) -> None:
    try:
        with st.status("Preparing mark…", expanded=False) as status:
            try:
                status.update(label="Rendering 512×512 grayscale copy…")
                analysis_bytes = to_grayscale_analysis_bytes(image_bytes)

                status.update(label="Encoding image (in memory)…")
                data_uri = prepare_image_for_analysis(analysis_bytes, "mark_grayscale.png")

                status.update(label="Sending to NVIDIA NIM…")
                description = generate_legal_description(
                    api_key=config["api_key"],
                    model=config["model"],
                    data_uri=data_uri,
                    temperature=config["temperature"],
                    max_tokens=config["max_tokens"],
                )
            except Exception:
                status.update(label="Analysis stopped.", state="error")
                raise
            status.update(label="Description drafted.", state="complete")

        if description:
            set_description(description)
            st.success("Description generated. Review it carefully before use.")
        else:
            st.warning("The model returned an empty response. Adjust the settings and retry.")

    except requests.exceptions.HTTPError as err:
        status_code = err.response.status_code if err.response is not None else None
        if status_code == 401:
            st.error(ERR_AUTH)
        elif status_code == 429:
            st.error(ERR_RATE_LIMIT)
        else:
            st.error(f"{ERR_API_STATUS} (HTTP {status_code})")
    except requests.exceptions.Timeout:
        st.error("The request timed out. The NVIDIA endpoint took too long to respond.")
    except requests.exceptions.ConnectionError:
        st.error(ERR_CONNECTION)
    except (UnidentifiedImageError, OSError):
        st.error(ERR_BAD_IMAGE)
    except Exception as exc:
        st.error(f"{ERR_UNEXPECTED} Details: {exc}")


def render_processing_module(image_bytes: Optional[bytes]) -> None:
    with st.container(border=True):
        section_header("C", "Image processing suite")
        st.markdown(
            '<div class="sec-sub">512×512 grayscale conversion with transparency handling, '
            "download, and base64 export.</div>",
            unsafe_allow_html=True,
        )

        if image_bytes is None:
            st.info("Upload a mark to enable processing.")
            return

        format_col, ratio_col = st.columns([1, 1])
        with format_col:
            export_format = st.selectbox(
                "Export format",
                EXPORT_FORMATS,
                index=EXPORT_FORMATS.index(DEFAULT_EXPORT_FORMAT),
                key="export_fmt",
            )
        with ratio_col:
            keep_proportions = st.checkbox(
                "Keep proportions",
                value=DEFAULT_KEEP_PROPORTIONS,
                key="keep_proportions",
                help=(
                    "Off: the mark is stretched to fill 512×512 exactly. "
                    "On: the mark is scaled to fit and centred on a 512×512 canvas."
                ),
            )

        try:
            export_bytes, preview_png, export_b64 = process_image(
                image_bytes, export_format, keep_proportions
            )
        except (UnidentifiedImageError, OSError):
            st.error(ERR_BAD_IMAGE)
            return
        except Exception:
            st.error("This image could not be processed. Try a different file or format.")
            return

        left, right = st.columns(2)
        with left:
            show_image(image_bytes, caption="Original upload")
        with right:
            ratio_note = "proportional" if keep_proportions else "stretched"
            show_image(preview_png, caption=f"Processed · 512×512 grayscale · {ratio_note}")

        if not keep_proportions:
            st.caption(
                "Proportions are off, so non-square marks are stretched to fill the frame. "
                "Turn the toggle on to pad instead of distort."
            )

        format_map = {
            "PNG": ("png", "image/png"),
            "JPG": ("jpg", "image/jpeg"),
            "JPEG": ("jpg", "image/jpeg"),
            "PDF": ("pdf", "application/pdf"),
        }
        extension, mime = format_map[export_format.upper()]
        st.download_button(
            "Download processed file",
            data=export_bytes,
            file_name=f"processed_grayscale_512x512.{extension}",
            mime=mime,
            key="dl_processed",
            type="primary",
        )

        b64_label = (
            "📋 Reveal base64 of the exported PDF"
            if export_format.upper() == "PDF"
            else "📋 Reveal base64 text string"
        )
        with st.expander(b64_label):
            st.code(export_b64, language=None)


def render_footer() -> None:
    st.markdown(
        '<div class="foot">Decision-support tool. Generated descriptions are drafts for '
        "qualified attorney review and are not legal advice or a substitute for "
        "professional judgment.</div>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()
    init_session_state()

    render_header()
    config = render_sidebar()
    image_bytes, _filename = render_uploader()

    tab_analysis, tab_processing = st.tabs(["⚖️  Legal analysis", "🎨  Image processing"])
    with tab_analysis:
        render_analysis_module(config, image_bytes)
    with tab_processing:
        render_processing_module(image_bytes)

    render_footer()


if __name__ == "__main__":
    main()
