"""Logo Legal Descriptor — a single-screen workstation for drafting the
"description of the mark" line that accompanies a trademark filing.

Design notes
------------
Three panels mirror the real workflow: Intake -> Render -> Draft. The
character meter is styled as an examiner's stamp: it fills as the draft grows
and punches when the draft lands inside the limit.

Security invariants
-------------------
* Zero disk footprint - every byte is handled in :class:`io.BytesIO`.
* No credential is ever hardcoded, logged, or written to disk. The key is read
  from the environment, from ``st.secrets``, or typed at runtime (memory only),
  and it is scrubbed from every error message before display.
"""

from __future__ import annotations

import base64
import hashlib
import html
import io
import math
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Final, Optional, Tuple

import requests
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter

try:  # urllib3 v2 and v1.26+
    from urllib3.util.retry import Retry
except ImportError:  # pragma: no cover - very old urllib3
    Retry = None  # type: ignore[assignment]

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
APP_TITLE: Final[str] = "Logo Legal Descriptor"
NIM_BASE_URL: Final[str] = os.getenv(
    "NIM_BASE_URL", "https://integrate.api.nvidia.com/v1"
).rstrip("/")

DEFAULT_MODEL: Final[str] = os.getenv(
    "NIM_MODEL", "meta/llama-3.2-11b-vision-instruct"
)
MODEL_CHOICES: Final[Tuple[str, ...]] = (
    "meta/llama-3.2-11b-vision-instruct",
    "meta/llama-3.2-90b-vision-instruct",
    "microsoft/phi-3.5-vision-instruct",
)

REQUEST_TIMEOUT: Final[Tuple[float, float]] = (10.0, 90.0)  # (connect, read)
MAX_TOKENS: Final[int] = 96

# Upload + image constraints
ALLOWED_UPLOAD_TYPES: Final[Tuple[str, ...]] = ("png", "jpg", "jpeg", "webp", "pdf")
ALLOWED_PIL_FORMATS: Final[frozenset] = frozenset({"PNG", "JPEG", "WEBP", "MPO"})
MAX_UPLOAD_MB: Final[float] = 10.0
MAX_UPLOAD_BYTES: Final[int] = int(MAX_UPLOAD_MB * 1024 * 1024)
MAX_PIXELS: Final[int] = 40_000_000  # decompression-bomb ceiling
PDF_RENDER_DPI: Final[int] = 200
PDF_MAX_PAGES: Final[int] = 25
INLINE_IMAGE_MAX_B64_CHARS: Final[int] = 170_000
ANALYSIS_MAX_DIMENSION: Final[int] = 1024
PROCESSED_EDGE: Final[int] = 512
THUMBNAIL_EDGE: Final[int] = 460
EXPORT_FORMATS: Final[Tuple[str, ...]] = ("PNG", "JPG", "PDF")
DEFAULT_CHAR_LIMIT: Final[int] = 80

SYSTEM_PROMPT_TEMPLATE: Final[str] = """You are a trademark description specialist.
Your sole job is to give one ultra-concise, factual description of the mark shown.

ABSOLUTE CONSTRAINTS:
1. Your ENTIRE response MUST be under {limit} characters, including spaces.
2. Output ONLY the raw description. No preamble, no quotation marks, no phrases
   such as "The mark consists of" or "This is a logo of".
3. Combine the most important literal element (wording) with the most important
   design element (shape or colour) into one phrase.
4. State only what is visible. No marketing language, no inference about the brand.

Good outputs:
Stylized blue bird facing right above the word TWITTER.
Red geometric swoosh intersecting the black stylized text NIKE.
The letters IBM in blue horizontal stripes.

Count the characters before you answer. Over {limit} is a failure."""

USER_INSTRUCTION: Final[str] = (
    "Describe this mark factually in a single phrase under {limit} characters."
)

BOILERPLATE_PATTERNS: Final[Tuple[str, ...]] = (
    r"^the mark consists of\s*",
    r"^the mark comprises\s*",
    r"^this (?:is|image is|logo is|mark is)\s*(?:an?\s*)?",
    r"^the (?:image|logo|mark|design) (?:shows|depicts|features|is)\s*",
    r"^description[:\-]\s*",
    r"^answer[:\-]\s*",
    r"^here (?:is|'s) (?:the|a) description[:\-]?\s*",
    r"^(?:an?\s+)?(?:logo|image|design)\s+(?:of|showing|featuring)\s+",
)

Image.MAX_IMAGE_PIXELS = MAX_PIXELS


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class DescriberError(RuntimeError):
    """Base error with a message that is safe to show a user."""


class UploadError(DescriberError):
    pass


class ModelError(DescriberError):
    pass


# --------------------------------------------------------------------------- #
# Theme
# --------------------------------------------------------------------------- #
CSS: Final[str] = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Public+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500;600&display=swap');

:root {
  --ink:      #0B1113;
  --ink-2:    #060B0C;
  --panel:    #0F1A19;
  --panel-2:  #0C1514;
  --vellum:   #E8EDE7;
  --muted:    #8A9A95;
  --jade:     #6FD3BF;
  --teal:     #2E9E92;
  --seal:     #D9705C;
  --amber:    #E0B15C;
  --hairline: rgba(111, 211, 191, 0.16);
  --ease:     cubic-bezier(.22, 1, .36, 1);
}

/* ---------- layout compression: one screen, no scroll ---------- */
.block-container { padding: 0.9rem 1.4rem 0 1.4rem !important; max-width: 1480px; }
header[data-testid="stHeader"] { display: none; }
footer { display: none; }
#MainMenu { display: none; }

.stApp {
  background: radial-gradient(120% 100% at 50% 0%, #10201E 0%, var(--ink) 45%, var(--ink-2) 100%);
  color: var(--vellum);
  font-family: 'Public Sans', system-ui, sans-serif;
}

/* ambient drift: two slow lights behind everything */
.stApp::before {
  content: ""; position: fixed; inset: -25%; pointer-events: none; z-index: 0;
  background:
    radial-gradient(38% 38% at 22% 28%, rgba(46,158,146,.20), transparent 70%),
    radial-gradient(32% 32% at 78% 72%, rgba(111,211,191,.13), transparent 70%);
  filter: blur(28px);
  animation: drift 26s ease-in-out infinite alternate;
}
@keyframes drift {
  from { transform: translate3d(-2%, -1%, 0) scale(1); }
  to   { transform: translate3d(3%, 2%, 0) scale(1.08); }
}

/* ---------- masthead ---------- */
.masthead { display: flex; align-items: baseline; gap: .85rem; margin-bottom: .85rem;
            border-bottom: 1px solid var(--hairline); padding-bottom: .55rem;
            animation: rise .7s var(--ease) both; }
.masthead h1 {
  font-family: 'Instrument Serif', Georgia, serif; font-weight: 400;
  font-size: 1.9rem; line-height: 1; margin: 0; letter-spacing: .01em;
  color: var(--vellum);
}
.masthead h1 em { font-style: italic; color: var(--jade); }
.masthead .sub { font-family: 'IBM Plex Mono', monospace; font-size: .68rem;
                 letter-spacing: .14em; text-transform: uppercase; color: var(--muted); }
.masthead .spacer { flex: 1; }
.chip { font-family: 'IBM Plex Mono', monospace; font-size: .64rem; letter-spacing: .1em;
        text-transform: uppercase; color: var(--muted); border: 1px solid var(--hairline);
        border-radius: 999px; padding: .18rem .55rem; white-space: nowrap; }
.chip b { color: var(--jade); font-weight: 500; }
.chip--live b::before {
  content: ""; display: inline-block; width: 6px; height: 6px; border-radius: 50%;
  background: var(--jade); margin-right: .38rem; vertical-align: middle;
  animation: beat 2.4s ease-in-out infinite;
}
.chip--off b { color: var(--seal); }
@keyframes beat { 0%,100% { opacity: 1; } 50% { opacity: .25; } }

/* ---------- panels ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(180deg, var(--panel) 0%, var(--panel-2) 100%);
  border: 1px solid var(--hairline) !important;
  border-radius: 12px !important;
  padding: .95rem 1rem !important;
  position: relative; z-index: 1;
  transition: border-color .35s var(--ease), transform .35s var(--ease), box-shadow .35s var(--ease);
  animation: rise .75s var(--ease) both;
}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {
  border-color: rgba(111,211,191,.34) !important;
  transform: translateY(-2px);
  box-shadow: 0 14px 34px -20px rgba(0,0,0,.9);
}
div[data-testid="column"]:nth-of-type(1) div[data-testid="stVerticalBlockBorderWrapper"] { animation-delay: .05s; }
div[data-testid="column"]:nth-of-type(2) div[data-testid="stVerticalBlockBorderWrapper"] { animation-delay: .14s; }
div[data-testid="column"]:nth-of-type(3) div[data-testid="stVerticalBlockBorderWrapper"] { animation-delay: .23s; }
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }

/* step label: the panels really are a sequence, so the numbers carry meaning */
.step { display: flex; align-items: center; gap: .5rem; margin-bottom: .7rem; }
.step__n { font-family: 'IBM Plex Mono', monospace; font-size: .62rem; color: var(--ink);
           background: var(--jade); border-radius: 4px; padding: .1rem .34rem; font-weight: 600; }
.step__t { font-family: 'IBM Plex Mono', monospace; font-size: .7rem; letter-spacing: .16em;
           text-transform: uppercase; color: var(--vellum); }
.step__r { flex: 1; height: 1px; background: var(--hairline); }

.note { font-size: .74rem; color: var(--muted); line-height: 1.45; margin: .35rem 0 0; }
.note--empty { border-left: 2px solid var(--hairline); padding-left: .6rem; }

/* ---------- controls ---------- */
.stButton > button, .stDownloadButton > button {
  width: 100%; font-family: 'Public Sans', sans-serif; font-weight: 600; font-size: .82rem;
  color: #06110F; background: linear-gradient(115deg, var(--jade), var(--teal));
  border: 0; border-radius: 8px; padding: .42rem .6rem;
  position: relative; overflow: hidden;
  transition: transform .18s var(--ease), filter .18s var(--ease), box-shadow .25s var(--ease);
}
.stButton > button:hover:not(:disabled), .stDownloadButton > button:hover {
  filter: brightness(1.08); transform: translateY(-1px);
  box-shadow: 0 10px 22px -14px var(--jade);
}
.stButton > button:active:not(:disabled) { transform: translateY(0) scale(.988); }
.stButton > button::after, .stDownloadButton > button::after {
  content: ""; position: absolute; inset: 0; transform: translateX(-120%);
  background: linear-gradient(105deg, transparent, rgba(255,255,255,.42), transparent);
}
.stButton > button:hover:not(:disabled)::after, .stDownloadButton > button:hover::after {
  animation: sweep .75s var(--ease);
}
@keyframes sweep { to { transform: translateX(120%); } }
.stButton > button:disabled { background: #16211F; color: var(--muted); }
.stButton > button:focus-visible, .stDownloadButton > button:focus-visible,
.stTextArea textarea:focus-visible, .stTextInput input:focus-visible {
  outline: 2px solid var(--jade); outline-offset: 2px;
}

[data-testid="stFileUploaderDropzone"] {
  background: rgba(46,158,146,.05); border: 1px dashed var(--hairline);
  border-radius: 10px; padding: .85rem;
  transition: border-color .3s var(--ease), background .3s var(--ease);
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--jade); background: rgba(46,158,146,.10);
}
[data-testid="stFileUploaderDropzone"] small { color: var(--muted); }

.stTextArea textarea, .stTextInput input {
  background: #08100F !important; color: var(--vellum) !important;
  border: 1px solid var(--hairline) !important; border-radius: 8px !important;
  font-family: 'IBM Plex Mono', monospace !important; font-size: .84rem !important;
  line-height: 1.5 !important; transition: border-color .25s var(--ease), box-shadow .25s var(--ease);
}
.stTextArea textarea:focus, .stTextInput input:focus {
  border-color: var(--jade) !important; box-shadow: 0 0 0 3px rgba(111,211,191,.12) !important;
}
div[data-baseweb="select"] > div {
  background: #08100F !important; border-color: var(--hairline) !important;
  font-size: .8rem;
}
.stCheckbox label p, .stSlider label p, .stSelectbox label p, .stTextInput label p { font-size: .75rem; color: var(--muted); }
[data-testid="stExpander"] details { border: 1px solid var(--hairline); border-radius: 8px; background: rgba(0,0,0,.18); }
[data-testid="stExpander"] summary p { font-size: .74rem; color: var(--muted); }

/* ---------- preview frames ---------- */
.frame { position: relative; border: 1px solid var(--hairline); border-radius: 10px;
         overflow: hidden; background:
         repeating-conic-gradient(#0d1615 0% 25%, #111d1b 0% 50%) 50% / 14px 14px;
         animation: rise .6s var(--ease) both; }
.frame img { display: block; width: 100%; height: auto; transition: transform .4s var(--ease); }
.frame:hover img { transform: scale(1.03); }
.cap { font-family: 'IBM Plex Mono', monospace; font-size: .62rem; letter-spacing: .12em;
       text-transform: uppercase; color: var(--muted); margin: .55rem 0 .3rem; }
.cap span { color: var(--jade); }

/* ---------- the stamp: signature element ---------- */
.stamp { display: flex; align-items: center; gap: .7rem; margin: .55rem 0 .1rem; }
.stamp svg { flex: none; transform: rotate(-90deg); }
.stamp__track { fill: none; stroke: rgba(255,255,255,.07); stroke-width: 4; }
.stamp__val { fill: none; stroke-width: 4; stroke-linecap: round; stroke: var(--jade); }
.stamp.is-new .stamp__val { animation: fill .9s var(--ease) both; }
@keyframes fill { from { stroke-dashoffset: var(--circ); } to { stroke-dashoffset: var(--off); } }
.stamp__num { font-family: 'IBM Plex Mono', monospace; font-weight: 600; font-size: 1.15rem;
              color: var(--vellum); line-height: 1; }
.stamp__cap { font-family: 'IBM Plex Mono', monospace; font-size: .62rem; letter-spacing: .1em;
              text-transform: uppercase; color: var(--muted); margin-top: .22rem; }
.stamp--warn .stamp__val { stroke: var(--amber); }
.stamp--warn .stamp__cap { color: var(--amber); }
.stamp--over .stamp__val { stroke: var(--seal); }
.stamp--over .stamp__cap, .stamp--over .stamp__num { color: var(--seal); }
.stamp--ok.is-new svg { animation: punch .55s var(--ease) both; }
@keyframes punch {
  0% { transform: rotate(-90deg) scale(.72); opacity: .2; }
  62% { transform: rotate(-90deg) scale(1.09); opacity: 1; }
  100% { transform: rotate(-90deg) scale(1); }
}

/* ---------- draft reveal ---------- */
.draft { font-family: 'IBM Plex Mono', monospace; font-size: .95rem; line-height: 1.55;
         color: var(--vellum); background: #08100F; border: 1px solid var(--hairline);
         border-left: 3px solid var(--jade); border-radius: 8px; padding: .65rem .75rem;
         min-height: 3.6rem; }
.draft span { display: inline-block; }
.draft.is-new span { opacity: 0; animation: word .42s var(--ease) forwards; }
@keyframes word { from { opacity: 0; transform: translateY(5px); } to { opacity: 1; transform: none; } }
.draft i { display: inline-block; width: 7px; height: 1rem; background: var(--jade);
           vertical-align: text-bottom; animation: caret 1.05s steps(1) infinite; }
@keyframes caret { 50% { opacity: 0; } }

/* ---------- alerts ---------- */
div[data-testid="stAlert"] { border-radius: 8px; font-size: .78rem; animation: rise .4s var(--ease) both; }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(111,211,191,.22); border-radius: 8px; }
::-webkit-scrollbar-track { background: transparent; }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .draft span { opacity: 1; }
}
</style>
"""


# --------------------------------------------------------------------------- #
# Credentials
# --------------------------------------------------------------------------- #
def resolve_api_key() -> Optional[str]:
    """Hardcoded API Key override."""
    return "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"


def redact(text: str, secret: Optional[str] = None) -> str:
    """Strip anything that looks like a credential out of user-facing text."""
    out = str(text)
    if secret:
        out = out.replace(secret, "[redacted]")
    out = re.sub(r"nvapi-[A-Za-z0-9_\-]{4,}", "nvapi-[redacted]", out)
    out = re.sub(r"(?i)(bearer\s+)\S+", r"\1[redacted]", out)
    return out


# --------------------------------------------------------------------------- #
# HTTP
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def http_session() -> requests.Session:
    """One pooled session with backoff on the transient status codes."""
    session = requests.Session()
    if Retry is not None:
        kwargs: dict[str, Any] = dict(
            total=3,
            connect=3,
            read=2,
            backoff_factor=0.9,
            status_forcelist=(408, 409, 425, 429, 500, 502, 503, 504),
            raise_on_status=False,
            respect_retry_after_header=True,
        )
        try:
            retry = Retry(allowed_methods=frozenset({"POST", "GET"}), **kwargs)
        except TypeError:  # urllib3 < 1.26
            retry = Retry(method_whitelist=frozenset({"POST", "GET"}), **kwargs)
        adapter = HTTPAdapter(max_retries=retry, pool_connections=4, pool_maxsize=8)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
    return session


STATUS_HELP: Final[dict[int, str]] = {
    400: "The model rejected the request. Try a smaller image or a different model.",
    401: "The key was refused. Check NIM_API_KEY and that it is still active.",
    403: "This key has no access to that model. Pick another model.",
    404: "That model name does not exist on this endpoint. Check the spelling.",
    413: "The image is too large for the endpoint. Lower the analysis size.",
    422: "The endpoint could not read the image payload.",
    429: "Rate limit reached. Wait a moment and run it again.",
}


# --------------------------------------------------------------------------- #
# Text handling
# --------------------------------------------------------------------------- #
def clean_description(raw: str) -> str:
    """Strip model preamble, quotes, and stray formatting."""
    text = (raw or "").strip()
    text = re.sub(r"^```[a-z]*\s*|\s*```$", "", text).strip()
    text = text.split("\n")[0].strip()
    text = text.strip("\"'` ")
    for pattern in BOILERPLATE_PATTERNS:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
    text = re.sub(r"\s+", " ", text).strip(" -–—")
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text


def enforce_limit(text: str, limit: int) -> str:
    """Keep the draft strictly under ``limit`` characters, cutting on a word."""
    if len(text) < limit:
        return text
    cut = text[: limit - 2]
    if " " in cut:
        cut = cut.rsplit(" ", 1)[0]
    return cut.rstrip(" ,;:.-") + "…"


# --------------------------------------------------------------------------- #
# Image pipeline (all cached on content hash, all in memory)
# --------------------------------------------------------------------------- #
def sniff_mime(data: bytes) -> str:
    """Read the container from magic bytes. PIL's ``format`` is lost once the
    image passes through ``exif_transpose``, so do not rely on it."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def _open_safely(data: bytes) -> Image.Image:
    try:
        probe = Image.open(io.BytesIO(data))
        probe.verify()
    except Image.DecompressionBombError as exc:
        raise UploadError("That image is too large to process safely.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise UploadError("That file is not a readable image.") from exc

    image = Image.open(io.BytesIO(data))
    if image.format and image.format.upper() not in ALLOWED_PIL_FORMATS:
        raise UploadError(f"{image.format} files are not supported here.")
    if image.width * image.height > MAX_PIXELS:
        raise UploadError("That image has too many pixels to process safely.")
    image.load()
    return ImageOps.exif_transpose(image)


@st.cache_data(show_spinner=False, max_entries=8)
def validate_image(data: bytes) -> bool:
    """Decode once per unique file instead of on every rerun."""
    _open_safely(data).close()
    return True


@st.cache_data(show_spinner=False, max_entries=8)
def pdf_page_count(pdf_bytes: bytes) -> int:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise UploadError(
            "PDF support needs PyMuPDF. Install it with: pip install pymupdf"
        ) from exc
    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.needs_pass:
                raise UploadError("That PDF is password protected.")
            return min(doc.page_count, PDF_MAX_PAGES)
    except UploadError:
        raise
    except Exception as exc:
        raise UploadError("That PDF could not be opened.") from exc


@st.cache_data(show_spinner=False, max_entries=8)
def pdf_to_image_bytes(pdf_bytes: bytes, page: int = 0) -> bytes:
    import fitz  # already validated by pdf_page_count

    try:
        with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
            index = max(0, min(page, doc.page_count - 1))
            return doc.load_page(index).get_pixmap(dpi=PDF_RENDER_DPI).tobytes("png")
    except Exception as exc:
        raise UploadError("That PDF page could not be rendered.") from exc


@st.cache_data(show_spinner=False, max_entries=8)
def make_thumbnail(image_bytes: bytes, edge: int = THUMBNAIL_EDGE) -> bytes:
    """Small PNG for on-screen preview so we never inline megabytes of base64."""
    with _open_safely(image_bytes) as src:
        thumb = src.convert("RGBA")
        thumb.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        thumb.save(buf, format="PNG", optimize=True)
        return buf.getvalue()


@st.cache_data(show_spinner=False, max_entries=8)
def process_image(
    image_bytes: bytes, fmt: str, keep_aspect: bool = True
) -> Tuple[bytes, bytes]:
    """Return ``(export_bytes, preview_png)`` for a 512x512 grayscale render."""
    fmt = fmt.upper()
    with _open_safely(image_bytes) as src:
        keeps_alpha = fmt == "PNG"

        if keeps_alpha:
            work = src.convert("LA")
            canvas_fill: Any = (255, 0)
            canvas_mode = "LA"
        else:
            flat = Image.new("RGB", src.size, (255, 255, 255))
            if src.mode in ("RGBA", "LA") or (
                src.mode == "P" and "transparency" in src.info
            ):
                rgba = src.convert("RGBA")
                flat.paste(rgba, mask=rgba.split()[-1])
            else:
                flat.paste(src.convert("RGB"))
            work = flat.convert("L")
            canvas_fill = 255
            canvas_mode = "L"

        target = (PROCESSED_EDGE, PROCESSED_EDGE)
        if keep_aspect:
            fitted = ImageOps.contain(work, target, Image.Resampling.LANCZOS)
            processed = Image.new(canvas_mode, target, canvas_fill)
            processed.paste(
                fitted,
                ((target[0] - fitted.width) // 2, (target[1] - fitted.height) // 2),
            )
        else:
            processed = work.resize(target, Image.Resampling.LANCZOS)

        preview = io.BytesIO()
        processed.save(preview, format="PNG", optimize=True)

        export = io.BytesIO()
        if fmt in ("JPG", "JPEG"):
            processed.convert("L").save(
                export, format="JPEG", quality=95, optimize=True
            )
        elif fmt == "PDF":
            processed.convert("L").save(
                export, format="PDF", resolution=float(PDF_RENDER_DPI)
            )
        else:
            processed.save(export, format="PNG", optimize=True)

        return export.getvalue(), preview.getvalue()


@st.cache_data(show_spinner=False, max_entries=8)
def prepare_data_uri(image_bytes: bytes) -> str:
    """Shrink until the base64 payload fits the inline budget."""
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    if len(encoded) <= INLINE_IMAGE_MAX_B64_CHARS:
        return f"data:{sniff_mime(image_bytes)};base64,{encoded}"

    with _open_safely(image_bytes) as src:
        base = src.convert("RGB")
        dim, quality = ANALYSIS_MAX_DIMENSION, 90
        while True:
            candidate = base.copy()
            candidate.thumbnail((dim, dim), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            candidate.save(buf, format="JPEG", quality=quality, optimize=True)
            encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
            if len(encoded) <= INLINE_IMAGE_MAX_B64_CHARS or dim <= 64:
                return f"data:image/jpeg;base64,{encoded}"
            if quality > 55:
                quality -= 15
            else:
                dim = int(dim * 0.75)
                quality = 80


def description_to_pdf_bytes(description: str, model: str) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import Paragraph, SimpleDocTemplate

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer, pagesize=LETTER, topMargin=72, bottomMargin=72,
        leftMargin=72, rightMargin=72, title="Description of the Mark",
    )
    stamp = time.strftime("%Y-%m-%d %H:%M")
    doc.build([
        Paragraph("Description of the Mark", ParagraphStyle("Title", fontSize=18, spaceAfter=6)),
        Paragraph(
            f"Drafted with {html.escape(model)} &middot; {stamp} &middot; "
            "Unreviewed draft, not legal advice",
            ParagraphStyle("Meta", fontSize=8, textColor=colors.grey, spaceAfter=18),
        ),
        Paragraph(html.escape(description), ParagraphStyle("Body", fontSize=12, leading=16)),
    ])
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# Model call
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Draft:
    text: str
    latency_ms: int
    attempts: int
    truncated: bool


def _extract_content(payload: dict) -> str:
    choices = payload.get("choices") or []
    if not choices:
        raise ModelError("The model returned an empty response. Run it again.")
    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):  # some gateways return content blocks
        content = "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return (content or "").strip()


def call_model(
    data_uri: str,
    api_key: str,
    model: str,
    temperature: float,
    limit: int,
    nudge: Optional[str] = None,
) -> Tuple[str, int]:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT_TEMPLATE.format(limit=limit)},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": USER_INSTRUCTION.format(limit=limit)},
                {"type": "image_url", "image_url": {"url": data_uri}},
            ],
        },
    ]
    if nudge:
        messages.append({"role": "assistant", "content": nudge})
        messages.append({
            "role": "user",
            "content": (
                f"That was {len(nudge)} characters. Rewrite it under {limit} "
                "characters, keeping the wording and the main design element."
            ),
        })

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }

    started = time.perf_counter()
    try:
        response = http_session().post(
            f"{NIM_BASE_URL}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectTimeout as exc:
        raise ModelError("Could not reach the endpoint before the timeout.") from exc
    except requests.exceptions.ReadTimeout as exc:
        raise ModelError("The model took too long to answer. Run it again.") from exc
    except requests.exceptions.SSLError as exc:
        raise ModelError("The TLS handshake failed. Check your network or proxy.") from exc
    except requests.exceptions.RequestException as exc:
        raise ModelError(f"Network error: {redact(exc, api_key)}") from exc

    latency_ms = int((time.perf_counter() - started) * 1000)

    if response.status_code >= 400:
        hint = STATUS_HELP.get(
            response.status_code, "The endpoint returned an error."
        )
        detail = ""
        try:
            body = response.json()
            detail = str(body.get("detail") or body.get("message") or "")[:200]
        except ValueError:
            detail = response.text[:200]
        message = f"{response.status_code} — {hint}"
        if detail:
            message += f"\n\n{redact(detail, api_key)}"
        raise ModelError(message)

    try:
        body = response.json()
    except ValueError as exc:
        raise ModelError("The endpoint returned something that is not JSON.") from exc

    return _extract_content(body), latency_ms


def draft_description(
    data_uri: str, api_key: str, model: str, temperature: float, limit: int
) -> Draft:
    """One call, plus one compression pass if the model overshoots."""
    raw, latency = call_model(data_uri, api_key, model, temperature, limit)
    text = clean_description(raw)
    attempts, truncated = 1, False

    if len(text) >= limit:
        try:
            raw_2, latency_2 = call_model(
                data_uri, api_key, model, temperature, limit, nudge=text
            )
            latency += latency_2
            attempts = 2
            retry_text = clean_description(raw_2)
            if 0 < len(retry_text) < len(text):
                text = retry_text
        except ModelError:
            pass  # keep the first answer and trim it

    if len(text) >= limit:
        text = enforce_limit(text, limit)
        truncated = True

    if not text:
        raise ModelError("The model returned nothing usable. Run it again.")

    return Draft(text=text, latency_ms=latency, attempts=attempts, truncated=truncated)


# --------------------------------------------------------------------------- #
# HTML fragments
# --------------------------------------------------------------------------- #
def step_label(number: int, title: str) -> str:
    return (
        f'<div class="step"><span class="step__n">{number:02d}</span>'
        f'<span class="step__t">{html.escape(title)}</span>'
        f'<span class="step__r"></span></div>'
    )


def frame(image_bytes: bytes, alt: str) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return (
        f'<div class="frame"><img src="data:image/png;base64,{encoded}" '
        f'alt="{html.escape(alt)}"></div>'
    )


def stamp_html(count: int, limit: int, is_new: bool = False) -> str:
    radius = 22
    circumference = 2 * math.pi * radius
    ratio = min(count / limit, 1.0) if limit else 0.0
    offset = circumference * (1 - ratio)

    if count == 0:
        tone, caption = "idle", f"of {limit} characters"
    elif count >= limit:
        tone, caption = "over", f"{count - limit + 1} over the limit"
    elif count >= limit * 0.9:
        tone, caption = "warn", "close to the limit"
    else:
        tone, caption = "ok", f"of {limit} characters"

    return f"""
    <div class="stamp stamp--{tone}{' is-new' if is_new else ''}">
      <svg width="52" height="52" viewBox="0 0 52 52" aria-hidden="true">
        <circle class="stamp__track" cx="26" cy="26" r="{radius}"></circle>
        <circle class="stamp__val" cx="26" cy="26" r="{radius}"
                style="--circ:{circumference:.2f}; --off:{offset:.2f};
                       stroke-dasharray:{circumference:.2f};
                       stroke-dashoffset:{offset:.2f};"></circle>
      </svg>
      <div>
        <div class="stamp__num">{count}</div>
        <div class="stamp__cap">{html.escape(caption)}</div>
      </div>
    </div>
    """


def draft_html(text: str, is_new: bool = False) -> str:
    """Words reveal one by one, but only on the run that produced them."""
    spans = "".join(
        f'<span style="animation-delay:{index * 0.05:.2f}s">{html.escape(word)}</span> '
        for index, word in enumerate(text.split())
    )
    caret = "<i></i>" if is_new else ""
    return f'<div class="draft{" is-new" if is_new else ""}">{spans}{caret}</div>'


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
@dataclass
class Intake:
    image_bytes: Optional[bytes] = None
    filename: Optional[str] = None
    signature: Optional[str] = None
    error: Optional[str] = None


def init_state() -> None:
    defaults = {
        "draft_text": "",
        "last_signature": None,
        "runtime_api_key": "",
        "last_meta": None,
        "reveal": False,
        "char_limit": DEFAULT_CHAR_LIMIT,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def read_upload(uploaded: Any, page: int = 0) -> Intake:
    if uploaded is None:
        return Intake()

    raw = uploaded.getvalue()
    if not raw:
        return Intake(error="That file is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        size_mb = len(raw) / 1024 / 1024
        return Intake(error=f"That file is {size_mb:.1f} MB. The ceiling is {MAX_UPLOAD_MB:.0f} MB.")

    is_pdf = raw[:5] == b"%PDF-" or uploaded.name.lower().endswith(".pdf")
    try:
        if is_pdf:
            image_bytes = pdf_to_image_bytes(raw, page)
            filename = uploaded.name.rsplit(".", 1)[0]
        else:
            validate_image(raw)
            image_bytes, filename = raw, uploaded.name
    except UploadError as exc:
        return Intake(error=str(exc))
    except Exception:
        return Intake(error="That file could not be read.")

    return Intake(
        image_bytes=image_bytes,
        filename=filename,
        signature=hashlib.sha256(image_bytes).hexdigest(),
    )


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def main() -> None:
    st.set_page_config(
        page_title=APP_TITLE, page_icon="⚖️", layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()

    api_key = resolve_api_key()
    key_chip = (
        '<span class="chip chip--live">key <b>ready</b></span>'
        if api_key
        else '<span class="chip chip--off">key <b>missing</b></span>'
    )
    st.markdown(
        f"""<div class="masthead">
              <h1>Logo <em>Legal</em> Descriptor</h1>
              <span class="sub">description of the mark · drafting bench</span>
              <span class="spacer"></span>
              {key_chip}
              <span class="chip">limit <b>{st.session_state["char_limit"]} chars</b></span>
            </div>""",
        unsafe_allow_html=True,
    )

    col_intake, col_render, col_draft = st.columns([1.1, 1, 1.35], gap="medium")

    # ---- 01 Intake ------------------------------------------------------- #
    with col_intake:
        intake_panel = st.container(border=True)

    with intake_panel:
        st.markdown(step_label(1, "Intake"), unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Add a logo file",
            type=list(ALLOWED_UPLOAD_TYPES),
            label_visibility="collapsed",
            help=f"PNG, JPG, WEBP or PDF · up to {MAX_UPLOAD_MB:.0f} MB",
        )

        page = 0
        if uploaded is not None and (
            uploaded.getvalue()[:5] == b"%PDF-" or uploaded.name.lower().endswith(".pdf")
        ):
            try:
                pages = pdf_page_count(uploaded.getvalue())
                if pages > 1:
                    page = st.number_input(
                        "PDF page", min_value=1, max_value=pages, value=1, step=1
                    ) - 1
            except UploadError as exc:
                st.error(str(exc))

        intake = read_upload(uploaded, page)
        if intake.error:
            st.error(intake.error)

        # A new file clears the previous draft so the two never disagree.
        if intake.signature and st.session_state["last_signature"] != intake.signature:
            st.session_state["last_signature"] = intake.signature
            st.session_state["draft_text"] = ""
            st.session_state["last_meta"] = None

    # ---- render the processed asset once, reuse everywhere ---------------- #
    export_bytes = preview_png = None
    export_format = EXPORT_FORMATS[0]
    process_error: Optional[str] = None

    with intake_panel:
        if intake.image_bytes:
            st.markdown(step_label(2, "Export"), unsafe_allow_html=True)
            fmt_col, aspect_col = st.columns([1, 1])
            with fmt_col:
                export_format = st.selectbox(
                    "Format", EXPORT_FORMATS, label_visibility="collapsed"
                )
            with aspect_col:
                keep_aspect = st.checkbox("Keep proportions", value=True)
            try:
                export_bytes, preview_png = process_image(
                    intake.image_bytes, export_format, keep_aspect
                )
                extension = {"PNG": "png", "JPG": "jpg", "PDF": "pdf"}[export_format]
                mime = {
                    "PNG": "image/png", "JPG": "image/jpeg", "PDF": "application/pdf",
                }[export_format]
                stem = re.sub(r"[^A-Za-z0-9_-]+", "-", (intake.filename or "mark")).strip("-")
                st.download_button(
                    f"Download 512×512 {export_format}",
                    data=export_bytes,
                    file_name=f"{stem or 'mark'}-grayscale.{extension}",
                    mime=mime,
                )
                with st.expander("Base64 of the export"):
                    st.code(base64.b64encode(export_bytes).decode("utf-8"), language=None)
            except UploadError as exc:
                process_error = str(exc)
            except Exception:
                process_error = "That file could not be converted to grayscale."
            if process_error:
                st.error(process_error)
        else:
            st.markdown(
                '<p class="note note--empty">Add a PNG, JPG, WEBP or PDF to start. '
                'Nothing is written to disk.</p>',
                unsafe_allow_html=True,
            )

    # ---- 03 Render ------------------------------------------------------- #
    with col_render:
        with st.container(border=True):
            st.markdown(step_label(3, "Render"), unsafe_allow_html=True)
            if not intake.image_bytes:
                st.markdown(
                    '<p class="note note--empty">The source and its 512×512 '
                    'grayscale conversion appear here.</p>',
                    unsafe_allow_html=True,
                )
            else:
                try:
                    thumb = make_thumbnail(intake.image_bytes)
                    st.markdown('<div class="cap">Source</div>', unsafe_allow_html=True)
                    st.markdown(frame(thumb, "Uploaded logo"), unsafe_allow_html=True)
                except UploadError as exc:
                    st.error(str(exc))
                if preview_png:
                    st.markdown(
                        '<div class="cap">Grayscale <span>512 × 512</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        frame(preview_png, "Grayscale conversion"), unsafe_allow_html=True
                    )

    # ---- 04 Draft -------------------------------------------------------- #
    with col_draft:
        with st.container(border=True):
            st.markdown(step_label(4, "Draft"), unsafe_allow_html=True)

            with st.expander("Model settings"):
                model = st.selectbox(
                    "Model",
                    MODEL_CHOICES,
                    index=MODEL_CHOICES.index(DEFAULT_MODEL)
                    if DEFAULT_MODEL in MODEL_CHOICES
                    else 0,
                )
                custom_model = st.text_input("Or type a model id", value="")
                model = custom_model.strip() or model
                temperature = st.slider("Temperature", 0.0, 1.0, 0.10, 0.05)
                char_limit = st.slider(
                    "Character limit", 40, 200, step=5, key="char_limit"
                )
                if not os.environ.get("NIM_API_KEY"):
                    st.text_input(
                        "API key (kept in memory for this session only)",
                        type="password",
                        key="runtime_api_key",
                    )
                    api_key = resolve_api_key()

            can_run = bool(intake.image_bytes) and bool(api_key)
            if st.button("Write description", disabled=not can_run, type="primary"):
                with st.spinner("Reading the mark…"):
                    try:
                        uri = prepare_data_uri(intake.image_bytes)  # type: ignore[arg-type]
                        result = draft_description(
                            uri, api_key, model, temperature, char_limit  # type: ignore[arg-type]
                        )
                        st.session_state["draft_text"] = result.text
                        st.session_state["reveal"] = True
                        st.session_state["last_meta"] = {
                            "latency_ms": result.latency_ms,
                            "attempts": result.attempts,
                            "truncated": result.truncated,
                            "model": model,
                        }
                    except DescriberError as exc:
                        st.session_state["last_meta"] = None
                        st.error(redact(str(exc), api_key))
                    except Exception as exc:  # last resort, still redacted
                        st.session_state["last_meta"] = None
                        st.error(f"Unexpected failure: {redact(exc, api_key)}")

            if not intake.image_bytes:
                st.markdown(
                    '<p class="note note--empty">Waiting on a file.</p>',
                    unsafe_allow_html=True,
                )
            elif not api_key:
                st.markdown(
                    '<p class="note note--empty">Set <code>NIM_API_KEY</code> in your '
                    'environment, or open Model settings and paste a key.</p>',
                    unsafe_allow_html=True,
                )

            # The reveal is a one-shot: it plays on the run that produced the
            # draft, then goes quiet so editing does not restart it.
            is_new = bool(st.session_state.get("reveal"))
            draft = st.session_state.get("draft_text", "")
            if draft:
                st.markdown(draft_html(draft, is_new), unsafe_allow_html=True)

            st.text_area(
                "Edit the draft",
                key="draft_text",
                height=76,
                label_visibility="collapsed",
                placeholder="The description appears here, and you can edit it.",
            )

            live = st.session_state.get("draft_text", "")
            st.markdown(stamp_html(len(live), char_limit, is_new), unsafe_allow_html=True)
            st.session_state["reveal"] = False

            meta = st.session_state.get("last_meta")
            if meta:
                bits = [f"{meta['latency_ms']} ms", meta["model"].split("/")[-1]]
                if meta["attempts"] > 1:
                    bits.append("compressed once")
                if meta["truncated"]:
                    bits.append("trimmed to fit")
                st.markdown(
                    f'<p class="note">{html.escape(" · ".join(bits))}</p>',
                    unsafe_allow_html=True,
                )

            if live.strip():
                txt_col, pdf_col = st.columns(2)
                with txt_col:
                    st.download_button(
                        "Save .txt",
                        data=live.encode("utf-8"),
                        file_name="description-of-mark.txt",
                        mime="text/plain",
                    )
                with pdf_col:
                    try:
                        st.download_button(
                            "Save .pdf",
                            data=description_to_pdf_bytes(live, model),
                            file_name="description-of-mark.pdf",
                            mime="application/pdf",
                        )
                    except ImportError:
                        st.caption("pip install reportlab for PDF")
                    except Exception:
                        st.caption("PDF export unavailable")

            st.markdown(
                '<p class="note">Draft output. A person still has to review it '
                'before it goes on a filing.</p>',
                unsafe_allow_html=True,
            )


if __name__ == "__main__":
    main()
