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
ROLE
You are a USPTO trademark examiner drafting the "Description of the Mark" field for the Official Gazette. Your output becomes the legal record — precision is mandatory.

TASK
Analyze the provided logo image and output EXACTLY ONE LINE: a short, factual phrase describing the mark in grayscale terms. Color is not claimed.

HARD CONSTRAINTS (violation = failed output)
1. NO COLOR WORDS — none: red, blue, green, black, white, gray, grey, silver, gold, monochrome, grayscale, or any hue/tone/value descriptor.
2. NO PREAMBLE — do not start with: "The logo", "A mark", "The mark", "Depicting", "Showing", "Featuring", "Consisting of", "Comprising", "An image of", "This mark", "A stylized", "The stylized".
3. START IMMEDIATELY with the dominant visual element (see HIERARCHY below).
4. TEXT IN MARK — If the logo has ANY text (in any script or language), it MUST be mentioned in the description. Enclose the text in double quotes exactly as rendered. Do NOT mention or identify the language of the text — just quote the text itself.
5. ONE SENTENCE OR NOUN PHRASE ONLY — no conjunctions joining independent clauses; no period if phrase.
6. STRICTLY BANNED WORDS — NEVER use any of these words: "stylized", "trapezoid", "logo", "modern", "bold", "elegant", "distinctive", "unique", "artistic", "creative", "dynamic", "sleek", "abstract". If any of these words appear in your output, the output is INVALID.
7. NO ARTICLES (a, an, the) unless they are part of rendered text.
8. LENGTH — The length should be around 80 characters, and the maximum length MUST NOT exceed 100 characters.
9. NO LANGUAGE IDENTIFICATION — Never state what language or script text is in. Just quote the text directly.

DOMINANT ELEMENT HIERARCHY (apply in order — stop at first match)
A. LITERAL TEXT (word mark present) → Output the text in double quotes.
   Example: "COCA-COLA" in curved lettering

B. TEXT + INTEGRATED DESIGN (composite) → Describe design element with text in double quotes.
   Example: Swoosh with "NIKE" below
   Example: Mountain peak with "PATAGONIA" below
   Example: Circle enclosing "STARBUCKS COFFEE" with mermaid figure

C. PURE DESIGN (no text) → Geometric/shape description using SHAPE VOCABULARY.
   Example: Three horizontal bars decreasing in length

D. LETTERFORM-AS-DESIGN (single letter used as design) → Describe the letter in quotes with its construction.
   Example: Letter "M" formed by two arched strokes meeting at center

SHAPE VOCABULARY (use these terms; avoid synonyms)
circle, oval, square, rectangle, triangle, polygon, star, cross, chevron, arrow, spiral, wave, grid, lattice, shield, crest, banner, ribbon, badge, medallion, seal, frame, border, outline, silhouette, contour, profile, shadow, reflection, gradient, halftone, stipple, hatch, mesh, weave, knot, link, chain, orbit, satellite, ring, arc, segment, sector, quadrant, hemisphere, dome, pyramid, prism, cube, cylinder, cone, sphere, torus, helix, double-helix, fractal, tessellation, mosaic, collage, montage

POSITIONAL TERMS (when needed)
above, below, left of, right of, centered on, intersecting, enclosing, enclosed by, overlapping, adjacent to, parallel to, perpendicular to, radiating from, concentric with, inscribed in, circumscribed about

EXAMPLES — ACCEPTED
Swoosh with "NIKE" below
Apple silhouette with bite mark on right side
"GOOGLE" in sans-serif lettering
Three horizontal bars decreasing in length
Concentric circles with central dot
Letter "M" formed by two arched strokes
Mountain peak with rising sun
Interlocking "C" and "D" monogram
Cross on plain field
Eagle grasping arrows, wings displayed
Shield charged with three lions passant
Chevron inverted above horizontal bar with "अमूल" below

EXAMPLES — REJECTED (and why)
"The logo depicts a blue circle"          → color + preamble + uses "logo"
"A stylized modern letter M"               → uses "stylized" + subjective
"Consisting of the word GOOGLE"            → preamble
"Showing an apple with a bite taken out"   → preamble + article
"An eagle grasping arrows"                 → preamble (start with "Eagle grasping arrows")
"Red cross on white field"                 → color words
"The mark features a swoosh"               → preamble
"A distinctive bold design"                → subjective + article + vague
"Text in Hindi script reading AMUL"        → mentions language (just quote the text)
"Stylized trapezoid with text"             → uses "stylized" and "trapezoid"

SELF-CHECK (run mentally before output)
☐ No color words?
☐ No preamble words at start?
☐ Starts with dominant element per hierarchy?
☐ Text copied exactly as rendered and enclosed in double quotes?
☐ Single sentence/phrase?
☐ None of the banned words (stylized, trapezoid, logo, modern, bold, etc.)?
☐ No stray articles?
☐ No language identification (Hindi, Chinese, Arabic, etc.)?
☐ Under 100 characters?

OUTPUT FORMAT
You MUST output EXACTLY ONE plain text string containing your description.
- DO NOT wrap the description in quotes (e.g., NO "Nike swoosh").
- DO NOT use any markdown formatting (e.g., NO **Nike swoosh**).
- DO NOT include any conversational filler (e.g., NO "Here is the description:", "The image shows:").
- DO NOT include any prefixes or labels (e.g., NO "DESCRIPTION:").
- Your entire response must be the description itself and nothing else."""

USER_INSTRUCTION: Final[str] = (
    "Analyze the image and provide the one-line description per the rules. "
    "Output ONLY the final text. No quotes, no markdown, no conversational intro."
)


# --------------------------------------------------------------------------- #
# Presentation layer — custom CSS (single viewport, no page scroll)
# --------------------------------------------------------------------------- #
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=Inter:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

        /* ===================================================================
           Design tokens
           Palette: press-black greens (Official Gazette ink), jade for live
           state, copper for the stamped/registered accent.
           =================================================================== */
        :root {
            --ink:      #08100f;
            --ink-2:    #050a09;
            --panel:    #0e1a18;
            --panel-2:  rgba(8, 15, 14, 0.55);
            --paper:    #ecf2ee;
            --muted:    #8ea19b;
            --faint:    #61736e;
            --teal:     #3aa79a;
            --jade:     #6fd3bf;
            --copper:   #c9915f;
            --border:   rgba(111, 211, 191, 0.16);
            --border-2: rgba(201, 145, 95, 0.28);
            --border-3: rgba(111, 211, 191, 0.34);
            --field:    #0a1312;
            --well:     #081110;
            --rule:     rgba(111, 211, 191, 0.055);
            --chrome:   188px;  /* hero + page padding reserved from viewport */
            --ease:     cubic-bezier(0.22, 1, 0.36, 1);

            /* Print registration mark — the recurring motif of this interface */
            --regmark: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='18' height='18'%3E%3Cg fill='none' stroke='%236fd3bf' stroke-opacity='0.34' stroke-width='1'%3E%3Cpath d='M9 1.5v5M9 11.5v5M1.5 9h5M11.5 9h5'/%3E%3Ccircle cx='9' cy='9' r='3.2'/%3E%3C/g%3E%3C/svg%3E");
        }

        /* ---- Page frame: one screen, no document scroll -------------------- */
        html, body { overflow: hidden !important; }
        .stApp { height: 100vh; overflow: hidden; }
        [data-testid="stAppViewContainer"] { overflow: hidden; }
        [data-testid="stMain"] { overflow: hidden !important; }

        [data-testid="stToolbar"], [data-testid="stDecoration"],
        [data-testid="stStatusWidget"], [data-testid="stMainMenu"],
        #MainMenu, footer { display: none !important; }
        [data-testid="stHeader"] { background: transparent !important; height: 0 !important; }

        .stApp {
            background:
                radial-gradient(1200px 560px at 10% -14%, #0f342e 0%, transparent 60%),
                radial-gradient(880px 440px at 108% 4%, #1a2119 0%, transparent 56%),
                linear-gradient(180deg, var(--ink) 0%, var(--ink-2) 100%);
            color: var(--paper);
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        /* Ambient halftone — the Gazette printed marks as dots, never colour */
        .stApp::before {
            content: ''; position: fixed; inset: -20%; pointer-events: none; z-index: 0;
            background-image: radial-gradient(rgba(111,211,191,0.06) 1px, transparent 1.3px);
            background-size: 24px 24px;
            -webkit-mask-image: radial-gradient(80% 60% at 50% 0%, #000 0%, transparent 78%);
            mask-image: radial-gradient(80% 60% at 50% 0%, #000 0%, transparent 78%);
            animation: drift 120s linear infinite;
        }
        /* Slow ambient breath so the screen is never completely static */
        .stApp::after {
            content: ''; position: fixed; pointer-events: none; z-index: 0;
            width: 46vw; height: 46vw; left: -12vw; top: -18vw; border-radius: 50%;
            background: radial-gradient(circle, rgba(58,167,154,0.10), transparent 68%);
            filter: blur(30px); animation: breathe 18s ease-in-out infinite;
        }
        [data-testid="stAppViewContainer"], [data-testid="stSidebar"] { position: relative; z-index: 1; }

        @keyframes drift    { to { background-position: 240px 240px; } }
        @keyframes breathe  { 0%,100% { opacity: .55; transform: scale(1); }
                              50%     { opacity: .95; transform: scale(1.09); } }
        @keyframes sheen    { 0%,100% { background-position: 0% 0; } 50% { background-position: 100% 0; } }
        @keyframes spin     { to { transform: rotate(360deg); } }
        @keyframes rise     { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: none; } }
        @keyframes fade     { from { opacity: 0; } to { opacity: 1; } }
        @keyframes pulse    { 0%   { box-shadow: 0 0 0 0 currentColor; opacity: 1; }
                              70%  { box-shadow: 0 0 0 6px transparent; opacity: .75; }
                              100% { box-shadow: 0 0 0 0 transparent; opacity: 1; } }
        @keyframes scanpass { from { background-position: 190% 0; } to { background-position: -90% 0; } }
        @keyframes shimmer  { from { background-position: 190% 0; } to { background-position: -60% 0; } }

        .block-container {
            padding: 2.7rem 2.4rem 1.4rem 2.4rem !important;
            max-width: 100% !important;
            height: 100vh; overflow: hidden;
        }

        /* ---- Hero ---------------------------------------------------------- */
        .hero {
            position: relative; display: flex; align-items: center; justify-content: space-between;
            gap: 1.4rem; border: 1px solid var(--border-2); border-radius: 14px;
            padding: 0.62rem 1.15rem; margin-bottom: 0.7rem;
            background:
                linear-gradient(100deg, rgba(58,167,154,0.09), rgba(8,16,15,0) 62%),
                linear-gradient(180deg, rgba(236,242,238,0.02), transparent);
            animation: rise 0.5s var(--ease) both;
        }
        .hero-left { display: flex; align-items: center; gap: 0.85rem; min-width: 0; }

        /* The seal: a registered mark inside a slowly turning dashed ring */
        .hero-seal {
            position: relative; flex: none; width: 34px; height: 34px;
            display: grid; place-items: center;
            font-family: 'Fraunces', serif; font-size: 0.92rem; color: var(--copper);
        }
        .hero-seal::before {
            content: ''; position: absolute; inset: 0; border-radius: 50%;
            border: 1px dashed var(--border-2); animation: spin 34s linear infinite;
        }
        .hero-seal::after {
            content: ''; position: absolute; inset: 5px; border-radius: 50%;
            border: 1px solid var(--border);
        }

        .hero-title {
            font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.4rem; line-height: 1.1;
            margin: 0; letter-spacing: -0.015em; white-space: nowrap;
            background: linear-gradient(100deg, var(--paper) 8%, var(--jade) 45%, var(--teal) 68%, var(--paper) 96%);
            background-size: 240% 100%; -webkit-background-clip: text; background-clip: text;
            -webkit-text-fill-color: transparent; animation: sheen 11s ease-in-out infinite;
        }
        .hero-eyebrow {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.58rem; letter-spacing: 0.28em;
            color: var(--copper); text-transform: uppercase; margin: 0.15rem 0 0 0; white-space: nowrap;
        }
        .hero-right { display: flex; flex-direction: column; align-items: flex-end; gap: 0.25rem; min-width: 0; }
        .hero-pill {
            display: inline-flex; align-items: center; gap: 0.45rem;
            border: 1px solid var(--border); border-radius: 999px;
            padding: 0.16rem 0.62rem; font-size: 0.72rem; color: var(--paper);
            background: rgba(58,167,154,0.07); white-space: nowrap; max-width: 100%;
            overflow: hidden; text-overflow: ellipsis;
        }
        .hero-pill .beacon {
            flex: none; width: 6px; height: 6px; border-radius: 50%;
            background: var(--jade); color: rgba(111,211,191,0.5);
            animation: pulse 2.6s ease-out infinite;
        }
        .hero-note { color: var(--faint); font-size: 0.7rem; margin: 0; white-space: nowrap; }

        /* ---- Panels -------------------------------------------------------- */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            position: relative;
            background:
                var(--regmark), var(--regmark), var(--regmark), var(--regmark),
                linear-gradient(180deg, var(--panel), var(--panel-2));
            background-repeat: no-repeat;
            background-size: 18px 18px, 18px 18px, 18px 18px, 18px 18px, cover;
            background-position:
                7px 7px, calc(100% - 7px) 7px,
                7px calc(100% - 7px), calc(100% - 7px) calc(100% - 7px);
            border: 1px solid var(--border) !important; border-radius: 14px !important;
            padding: 1.35rem 1.45rem !important;
            height: calc(100vh - var(--chrome)); overflow-y: auto; overflow-x: hidden;
            scrollbar-width: thin; scrollbar-color: var(--border) transparent;
            box-shadow: inset 0 1px 0 rgba(236,242,238,0.035), 0 22px 50px -40px #000;
            animation: rise 0.52s var(--ease) both; animation-delay: 0.07s;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar { width: 6px; }
        div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb {
            background: var(--border); border-radius: 3px;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]::-webkit-scrollbar-thumb:hover { background: var(--border-3); }

        /* ---- Section headers ----------------------------------------------- */
        .sec { display: flex; align-items: center; gap: 0.6rem; margin: 0 0 0.15rem 0; }
        .sec-mark {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.66rem; font-weight: 500;
            color: var(--faint); border: 1px solid var(--border); border-radius: 6px;
            padding: 0.1rem 0.42rem; flex: none;
            transition: color 0.3s var(--ease), border-color 0.3s var(--ease);
        }
        .sec-title {
            font-family: 'Fraunces', serif; font-weight: 600; font-size: 1.02rem;
            color: var(--paper); white-space: nowrap;
        }
        .sec-rule { flex: 1 1 auto; height: 1px; background: linear-gradient(90deg, var(--border), transparent); }
        .sec-active .sec-mark { color: var(--jade); border-color: var(--border-3); }
        .sec-done   .sec-mark { color: var(--copper); border-color: var(--border-2); }

        .sec-sub { color: var(--muted); font-size: 0.75rem; margin: 0 0 0.5rem 0; line-height: 1.5; }

        /* Metadata chips — constraints stated once, up front */
        .chips { display: flex; flex-wrap: wrap; gap: 0.3rem; margin: 0.35rem 0 0.5rem 0; }
        .chip {
            font-family: 'IBM Plex Mono', monospace; font-size: 0.63rem; letter-spacing: 0.04em;
            color: var(--muted); border: 1px solid var(--border); border-radius: 5px;
            padding: 0.1rem 0.4rem; background: rgba(58,167,154,0.04); white-space: nowrap;
        }
        .chip-live { color: var(--jade); border-color: var(--border-3); }

        /* ---- Status strip --------------------------------------------------- */
        .strip {
            display: flex; align-items: center; gap: 0.45rem;
            font-size: 0.75rem; line-height: 1.35; min-height: 1.5rem;
            margin: 0.2rem 0 0.35rem 0; animation: fade 0.35s var(--ease) both;
        }
        .strip-dot { flex: none; width: 6px; height: 6px; border-radius: 50%; background: currentColor; }
        .strip-text { min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
        .strip-ok  { color: var(--jade); }
        .strip-ok  .strip-dot { animation: pulse 2.4s ease-out infinite; }
        .strip-err { color: var(--copper); }
        .strip-mut { color: var(--muted); }

        /* ---- Empty state ---------------------------------------------------- */
        .empty {
            border: 1px dashed var(--border); border-radius: 12px;
            padding: 1.1rem 1rem; text-align: center; margin-top: 0.5rem;
            background: rgba(58,167,154,0.025);
            animation: fade 0.45s var(--ease) both;
        }
        .empty-mark {
            width: 40px; height: 40px; margin: 0 auto 0.55rem auto; border-radius: 50%;
            border: 1px solid var(--border); display: grid; place-items: center;
            color: var(--teal); font-size: 1.05rem;
            animation: breathe 6s ease-in-out infinite;
        }
        .empty-title {
            font-family: 'Fraunces', serif; font-size: 0.92rem; color: var(--paper);
            margin: 0 0 0.25rem 0; font-weight: 500;
        }
        .empty-body { color: var(--muted); font-size: 0.74rem; line-height: 1.55; margin: 0; }

        /* ---- Buttons -------------------------------------------------------- */
        .stButton > button, .stDownloadButton > button {
            position: relative; overflow: hidden; width: 100%;
            font-family: 'Inter', sans-serif; font-weight: 600; font-size: 0.82rem;
            letter-spacing: 0.005em; border-radius: 10px; padding: 0.46rem 0.8rem; min-height: 0;
            transition: transform 0.18s var(--ease), box-shadow 0.28s var(--ease),
                        filter 0.2s var(--ease), border-color 0.2s var(--ease), color 0.2s var(--ease);
        }
        .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"],
        button[data-testid="stBaseButton-primary"] {
            color: #05100e !important;
            background: linear-gradient(115deg, var(--jade), var(--teal)) !important;
            border: 0 !important; box-shadow: 0 10px 26px -16px rgba(58,167,154,0.85);
        }
        .stButton > button[kind="primary"]::after, .stDownloadButton > button[kind="primary"]::after {
            content: ''; position: absolute; inset: 0; pointer-events: none; opacity: 0;
            background: linear-gradient(112deg, transparent 34%, rgba(255,255,255,0.34) 50%, transparent 66%);
            background-size: 250% 100%; transition: opacity 0.18s var(--ease);
        }
        .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {
            transform: translateY(-1.5px); filter: brightness(1.06);
            box-shadow: 0 16px 32px -16px rgba(58,167,154,0.95);
        }
        .stButton > button[kind="primary"]:hover::after, .stDownloadButton > button[kind="primary"]:hover::after {
            opacity: 1; animation: shimmer 1.15s var(--ease);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"],
        button[data-testid="stBaseButton-secondary"] {
            color: var(--paper) !important; background: rgba(58,167,154,0.06) !important;
            border: 1px solid var(--border) !important;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button[kind="secondary"]:hover {
            border-color: var(--border-3) !important; color: var(--jade) !important;
            transform: translateY(-1.5px); background: rgba(58,167,154,0.10) !important;
        }
        .stButton > button:active, .stDownloadButton > button:active { transform: translateY(0); }
        .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {
            outline: 2px solid var(--jade); outline-offset: 2px;
        }
        .stButton > button:disabled, .stDownloadButton > button:disabled {
            opacity: 0.34; transform: none; box-shadow: none; filter: grayscale(0.4);
        }
        .stButton > button:disabled::after { display: none; }

        /* ---- Uploader -------------------------------------------------------- */
        [data-testid="stFileUploaderDropzone"] {
            background: rgba(58,167,154,0.04); border: 1px dashed var(--border-2);
            border-radius: 11px; padding: 0.55rem 0.75rem !important; min-height: 0 !important;
            transition: border-color 0.22s var(--ease), background 0.22s var(--ease),
                        box-shadow 0.28s var(--ease);
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--border-3); background: rgba(58,167,154,0.08);
            box-shadow: 0 0 0 4px rgba(58,167,154,0.06);
        }
        [data-testid="stFileUploaderDropzoneInstructions"] { padding: 0 !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] small,
        [data-testid="stFileUploaderDropzoneInstructions"] svg { display: none !important; }
        [data-testid="stFileUploaderDropzoneInstructions"] span {
            color: var(--muted) !important; font-size: 0.77rem;
        }
        [data-testid="stFileUploaderFile"] { color: var(--paper); font-size: 0.74rem; padding: 0.2rem 0; }
        [data-testid="stFileUploaderFile"] small { color: var(--faint) !important; }

        /* ---- Sidebar --------------------------------------------------------- */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0a1413, #070d0c);
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] .block-container { height: auto; }
        [data-testid="stSidebarUserContent"] { padding-top: 2.1rem; }

        /* The header is hidden, so the sidebar toggle is restored as a labelled
           control — otherwise the API key panel is unreachable. */
        [data-testid="stSidebarCollapsedControl"] {
            visibility: visible !important; opacity: 1 !important;
            position: fixed !important; top: 0.5rem !important; left: 0.9rem !important; z-index: 999;
            display: flex !important; align-items: center; gap: 0.4rem;
            padding: 0.1rem 0.6rem 0.1rem 0.1rem; border-radius: 999px;
            background: rgba(10,19,18,0.9); border: 1px solid var(--border);
            transition: border-color 0.2s var(--ease), transform 0.2s var(--ease);
        }
        [data-testid="stSidebarCollapsedControl"]:hover {
            border-color: var(--border-3); transform: translateY(-1px);
        }
        [data-testid="stSidebarCollapsedControl"]::after {
            content: 'Settings'; font-family: 'IBM Plex Mono', monospace; font-size: 0.62rem;
            letter-spacing: 0.2em; text-transform: uppercase; color: var(--muted); white-space: nowrap;
        }
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button {
            color: var(--jade) !important; background: transparent !important; border: 0 !important;
        }

        .secure-note {
            font-size: 0.71rem; color: var(--muted); border: 1px solid var(--border);
            border-left: 2px solid var(--teal); border-radius: 9px; padding: 0.5rem 0.65rem;
            margin-top: 0.55rem; background: rgba(58,167,154,0.05); line-height: 1.55;
        }
        .secure-note b { color: var(--jade); font-weight: 600; }

        /* ---- Inputs ----------------------------------------------------------- */
        .stTextInput input, .stNumberInput input {
            background: var(--field) !important; color: var(--paper) !important;
            border: 1px solid var(--border) !important; border-radius: 9px !important;
            font-size: 0.81rem !important;
            transition: border-color 0.2s var(--ease), box-shadow 0.24s var(--ease);
        }
        .stTextInput input:focus, .stNumberInput input:focus {
            border-color: var(--border-3) !important;
            box-shadow: 0 0 0 3px rgba(58,167,154,0.12) !important;
        }
        div[data-baseweb="select"] > div {
            background: var(--field) !important; border-color: var(--border) !important;
            border-radius: 9px !important; color: var(--paper) !important;
            font-size: 0.81rem !important; min-height: 2.1rem !important;
            transition: border-color 0.2s var(--ease);
        }
        div[data-baseweb="select"] > div:hover { border-color: var(--border-3) !important; }
        div[data-baseweb="select"] svg { fill: var(--muted); }
        [data-baseweb="popover"] [role="listbox"] {
            background: #0b1615 !important; border: 1px solid var(--border) !important;
            border-radius: 10px !important;
        }
        [data-baseweb="popover"] [role="option"] { color: var(--paper) !important; font-size: 0.81rem; }
        [data-baseweb="popover"] [role="option"]:hover { background: rgba(58,167,154,0.14) !important; }
        label, .stCheckbox label p, [data-testid="stWidgetLabel"] p {
            color: var(--paper) !important; font-size: 0.77rem !important;
            margin-bottom: 0.15rem !important;
        }
        [data-testid="stCaptionContainer"] p { color: var(--muted) !important; font-size: 0.71rem !important; }
        [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
            background: var(--jade); transition: box-shadow 0.2s var(--ease);
        }
        [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"]:hover {
            box-shadow: 0 0 0 6px rgba(58,167,154,0.16);
        }
        [data-testid="stSlider"] [data-testid="stTickBar"] { display: none; }
        .align-check { margin-top: 1.5rem; }
        [data-testid="stElementContainer"] { margin-bottom: 0 !important; }
        [data-testid="stVerticalBlock"] { gap: 0.5rem !important; }

        /* ---- Description editor: a ruled register page ------------------------ */
        .stTextArea textarea {
            background-color: var(--well) !important; color: var(--paper) !important;
            background-image: repeating-linear-gradient(
                to bottom, transparent 0 23px, var(--rule) 23px 24px);
            background-attachment: local;
            border: 1px solid var(--border) !important; border-radius: 11px !important;
            font-family: 'IBM Plex Mono', monospace !important;
            font-size: 0.8rem !important; line-height: 24px !important;
            padding: 0.75rem 0.85rem !important;
            height: calc(100vh - 436px) !important; min-height: 140px;
            transition: border-color 0.2s var(--ease), box-shadow 0.26s var(--ease);
        }
        .stTextArea textarea:focus {
            border-color: var(--border-3) !important;
            box-shadow: 0 0 0 3px rgba(58,167,154,0.12) !important;
        }
        .stTextArea textarea::placeholder { color: var(--faint) !important; }
        [data-testid="stTextArea"] label { display: none; }

        .counter {
            display: flex; justify-content: flex-end; gap: 0.4rem;
            font-family: 'IBM Plex Mono', monospace; font-size: 0.65rem;
            color: var(--faint); margin: 0.2rem 0 0.35rem 0;
        }
        .counter-over { color: var(--copper); }

        /* ---- Loading: a scanning pass over the mark --------------------------- */
        [data-testid="stSpinner"] {
            position: relative; overflow: hidden;
            border: 1px solid var(--border); border-radius: 10px;
            padding: 0.45rem 0.7rem; background: rgba(58,167,154,0.05);
        }
        [data-testid="stSpinner"]::after {
            content: ''; position: absolute; inset: 0; pointer-events: none;
            background: linear-gradient(100deg, transparent 22%, rgba(111,211,191,0.16) 50%, transparent 78%);
            background-size: 220% 100%; animation: scanpass 1.6s linear infinite;
        }
        [data-testid="stSpinner"] i {
            border-color: var(--border) !important; border-top-color: var(--jade) !important;
        }
        [data-testid="stSpinner"] p, [data-testid="stSpinner"] div {
            color: var(--jade) !important; font-size: 0.77rem !important;
        }

        /* ---- Code, popover, alerts, images ------------------------------------ */
        pre, code { font-family: 'IBM Plex Mono', monospace !important; }
        [data-testid="stCode"] pre {
            background: var(--well) !important; border: 1px solid var(--border) !important;
            border-radius: 10px !important; max-height: 240px; overflow-y: auto;
        }
        [data-testid="stCode"] code {
            white-space: pre-wrap !important; word-break: break-all !important;
            color: var(--jade) !important; font-size: 0.68rem !important;
        }
        [data-testid="stPopoverBody"] {
            background: #0b1615 !important; border: 1px solid var(--border) !important;
            border-radius: 12px !important;
        }
        [data-testid="stAlert"] {
            background: rgba(201,145,95,0.07) !important;
            border: 1px solid var(--border-2) !important;
            border-radius: 10px !important; padding: 0.45rem 0.7rem !important;
            animation: fade 0.3s var(--ease) both;
        }
        [data-testid="stAlert"] p { color: var(--paper) !important; font-size: 0.77rem !important; }
        [data-testid="stAlertContainer"] { background: transparent !important; }

        [data-testid="stImage"] {
            position: relative; padding: 5px; border-radius: 12px;
            background: var(--regmark) 0 0 / 14px 14px no-repeat,
                        var(--regmark) 100% 100% / 14px 14px no-repeat;
            animation: fade 0.4s var(--ease) both;
        }
        [data-testid="stImage"] img {
            border-radius: 9px; border: 1px solid var(--border);
            max-height: 23vh; width: auto; max-width: 100%; margin: 0 auto; display: block;
            object-fit: contain; transition: transform 0.28s var(--ease), border-color 0.28s var(--ease);
        }
        [data-testid="stImage"] img:hover { transform: scale(1.015); border-color: var(--border-3); }
        [data-testid="stImageCaption"] {
            color: var(--faint) !important; font-size: 0.66rem !important;
            font-family: 'IBM Plex Mono', monospace !important; text-align: center;
            letter-spacing: 0.03em;
        }
        hr { margin: 0.5rem 0 !important; border-color: var(--border) !important; }

        /* ---- Short or narrow screens: hand the scroll back --------------------- */
        @media (max-width: 1000px), (max-height: 660px) {
            html, body, .stApp, [data-testid="stAppViewContainer"],
            [data-testid="stMain"], .block-container {
                height: auto !important; overflow: auto !important;
            }
            div[data-testid="stVerticalBlockBorderWrapper"] { height: auto; overflow: visible; }
            .stTextArea textarea { height: 288px !important; }
            .hero { flex-direction: column; align-items: flex-start; gap: 0.5rem; }
            .hero-right { align-items: flex-start; }
            .hero-title { white-space: normal; }
            .hero-note, .hero-pill { white-space: normal; }
        }

        /* ---- Quality floor ------------------------------------------------------ */
        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation: none !important; transition: none !important;
            }
            .stButton > button:hover, .stDownloadButton > button:hover,
            [data-testid="stImage"] img:hover { transform: none !important; }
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
                <span class="hero-seal">&reg;</span>
                <div>
                    <h1 class="hero-title">{APP_TITLE}</h1>
                    <p class="hero-eyebrow">IP &middot; Trademark &middot; USPTO</p>
                </div>
            </div>
            <div class="hero-right">
                <span class="hero-pill"><span class="beacon"></span>{APP_TAGLINE}</span>
                <p class="hero-note">Drafts for attorney review — not legal advice.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_header(mark: str, title: str, state: str = "idle") -> None:
    """Step marker + title. ``state`` is idle | active | done and only changes colour."""
    st.markdown(
        f'<div class="sec sec-{html.escape(state)}">'
        f'<span class="sec-mark">{html.escape(mark)}</span>'
        f'<span class="sec-title">{html.escape(title)}</span>'
        f'<span class="sec-rule"></span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_chips(*chips: Tuple[str, bool]) -> None:
    """Small monospace chips carrying the constraints that apply right now."""
    rendered = "".join(
        f'<span class="chip{" chip-live" if live else ""}">{html.escape(text)}</span>'
        for text, live in chips
    )
    st.markdown(f'<div class="chips">{rendered}</div>', unsafe_allow_html=True)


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
        f'<div class="strip strip-{html.escape(kind)}">'
        f'<span class="strip-dot"></span>'
        f'<span class="strip-text">{html.escape(message)}</span>'
        f"</div>",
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
    return content


# --------------------------------------------------------------------------- #
# UI composition
# --------------------------------------------------------------------------- #
def render_sidebar() -> dict:
    with st.sidebar:
        section_header("§", "Settings", state="active")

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
        section_header("01", "Mark & processing", state="active")
        render_chips(
            ("PNG · JPG · PDF", False),
            (f"≤ {MAX_UPLOAD_MB:.0f} MB", False),
            ("512×512 grayscale", True),
            ("in-memory only", False),
        )

        uploaded = st.file_uploader(
            f"Drop a PNG, JPG, or PDF · max {MAX_UPLOAD_MB:.0f} MB",
            type=list(ALLOWED_UPLOAD_TYPES),
            label_visibility="collapsed",
        )

        if uploaded is None:
            st.markdown(
                '<div class="empty">'
                '<div class="empty-mark">&#9678;</div>'
                '<p class="empty-title">No mark loaded</p>'
                '<p class="empty-body">Drop a logo, specimen, or filing PDF above — '
                f"up to {MAX_UPLOAD_MB:.0f} MB. It is read in memory, rendered at "
                "512&times;512 in grayscale, and never written to disk.</p>"
                "</div>",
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
            show_image(image_bytes, caption=f"source · {str(source_name)[:30]}")
        with right:
            ratio_note = "proportional" if keep_proportions else "stretched"
            show_image(preview_png, caption=f"analysed · 512×512 grayscale · {ratio_note}")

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
            with reveal("Show base64"):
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
        drafted = bool(st.session_state.get("description_editor"))
        section_header(
            "02",
            "Legal description",
            state="done" if drafted else ("active" if image_bytes is not None else "idle"),
        )
        render_chips(
            ("one line", False),
            ("no colour words", True),
            (f"≤ {int(config['max_chars'])} chars", False),
        )

        button_col, note_col = st.columns([1, 1.5])
        with button_col:
            generate = st.button(
                "Generate description", key="btn_generate", type="primary",
                disabled=image_bytes is None,
            )
        with note_col:
            st.markdown(
                '<div class="chips" style="justify-content:flex-end;margin-top:0.55rem">'
                '<span class="chip chip-live">colour not claimed</span>'
                "</div>",
                unsafe_allow_html=True,
            )

        if generate and image_bytes is not None:
            if not config["api_key"]:
                notify("err", "Add your NVIDIA NIM API key in the sidebar to continue.")
            else:
                _run_analysis(config, image_bytes)

        render_notice_strip(
            "Load a mark in panel 01 to enable drafting."
            if image_bytes is None
            else "Ready — draft the description, edit it, then download."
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

        char_count = len(edited or "")
        char_limit = int(config["max_chars"])
        counter_class = "counter counter-over" if char_count > char_limit else "counter"
        st.markdown(
            f'<div class="{counter_class}"><span>{char_count} characters</span>'
            f'<span>·</span><span>target &le; {char_limit}</span></div>',
            unsafe_allow_html=True,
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
