# Logo Legal Descriptor

An in-memory Streamlit workstation that drafts USPTO-style "description of the mark"
statements from an uploaded logo, and produces a 512×512 grayscale rendition of the same
mark for filing or reference.

Nothing touches disk. Every byte moves through `io.BytesIO`.

---

## Why the analysis runs in grayscale

A description that names colours narrows the claim to those colours. If the drafted
statement says the wording appears in navy blue and the border in gold, the registration
reads as limited to that colour scheme, and a competitor using the same mark in different
colours has more room to argue.

So the vision model never sees the colour original. Before analysis the mark is:

1. flattened onto a white matte (any transparency composited away),
2. desaturated to 8-bit grayscale,
3. scaled — **proportions preserved** — onto a padded 512×512 canvas.

That rendition is what gets base64-encoded and sent to NVIDIA NIM. The system prompt
reinforces it: no colour term may appear anywhere in the output, and section 4 reproduces
a fixed statement verbatim:

> The mark is shown in black and white; color is not claimed as a feature of the mark, and
> the drawing is not limited to any particular color. The mark may be displayed in any
> color or combination of colors.

Section 6 closes with the sentence "Color is not claimed as a feature of the mark."
Where tone distinguishes two elements, the model may only use achromatic vocabulary:
light, dark, solid fill, outline, shaded, negative space, reversed-out.

**One caveat worth checking every time.** Desaturation can collapse two chromatically
distinct areas into near-identical grays — a mid-red on a mid-green is the classic case —
and the model may then describe them as a single shape. The grayscale preview sits beside
the original in the left panel; confirm the element boundaries are still visible there
before you rely on the enumeration.

---

## Install

Requires Python 3.9 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

The app opens at `http://localhost:8501`.

---

## API key

The app resolves a key in this order:

1. the sidebar override field,
2. the `NIM_API_KEY` constant in `app.py`,
3. the `NVIDIA_NIM_API_KEY` environment variable.

The sidebar shows which source is in use. The environment variable is the one to prefer:

```bash
export NVIDIA_NIM_API_KEY="nvapi-…"     # Windows: setx NVIDIA_NIM_API_KEY "nvapi-…"
```

A key committed to source is a key that leaks. If the hardcoded value in `app.py` has ever
been shared, pushed, or pasted anywhere, rotate it at
[build.nvidia.com](https://build.nvidia.com) and clear the constant.

Only vision-capable models work, since the payload carries an image. Both entries in the
model picker qualify.

---

## Using it

Everything sits on one screen. The page does not scroll.

```
┌──────────────────────────────────────────────────────────────┐
│  Logo Legal Descriptor          grayscale · no colour claimed │
├───────────────────────────┬──────────────────────────────────┤
│ 01  Mark & processing     │ 02  Legal description            │
│  ├ upload                 │  ├ Generate description          │
│  ├ format · proportions   │  ├ status line                   │
│  ├ original ┊ grayscale   │  ├ editable draft (fills panel)  │
│  └ download ┊ base64      │  └ Download PDF ┊ Download .txt   │
└───────────────────────────┴──────────────────────────────────┘
```

**Left panel** — upload a PNG, JPG, or PDF up to 10 MB. Multi-page PDFs prompt for a page
number and rasterize that page at 200 DPI in memory. The original and the 512×512
grayscale rendition sit side by side, with the export controls above and the download plus
base64 popover below.

**Right panel** — generates the six-section description: mark type, literal elements,
graphical/design elements, colour claim, spatial composition, and the formal "The mark
consists of" paragraph. The draft is editable in place and edits flow into both downloads.

Settings live in the sidebar, collapsed by default. Open it with the arrow at the top left
to change the model, temperature, token budget, or API key.

Results and errors appear as a toast plus a one-line status strip above the editor, so
nothing ever pushes the layout out of the viewport. Long content stays inside its panel:
the base64 string opens in a floating popover, and each panel scrolls internally on a thin
scrollbar rather than moving the page.

Below roughly 1000 px wide or 620 px tall the single-screen lock releases and the page
scrolls normally — a phone or a short window can't hold the full layout honestly.

| Control | Default | Behaviour |
|---|---|---|
| Export format | **PDF** | PDF, PNG, JPG, or JPEG. PNG is the only format that preserves transparency; the others composite onto white. |
| Keep proportions | **Off** | Off stretches the mark to fill 512×512 exactly. On scales it to fit and centres it on a padded canvas. |

Leaving proportions off distorts non-square marks — a circle becomes an oval. Turn it on
when true geometry matters. This toggle affects the *export* only; the copy sent to the
model always preserves proportions, so the model never describes distorted geometry.

---

## Configuration

Constants sit at the top of `app.py`:

| Constant | Default | Purpose |
|---|---|---|
| `MAX_UPLOAD_MB` | `10.0` | Upload ceiling |
| `PDF_RENDER_DPI` | `200` | Rasterization DPI for PDF input and PDF export |
| `PROCESSED_EDGE` | `512` | Output square edge, and the analysis rendition edge |
| `DEFAULT_EXPORT_FORMAT` | `"PDF"` | Preselected export format |
| `DEFAULT_KEEP_PROPORTIONS` | `False` | Preselected state of the proportions toggle |
| `INLINE_IMAGE_MAX_B64_CHARS` | `170_000` | NIM inline-image cap; larger images are downscaled and re-encoded automatically |
| `DEFAULT_TEMPERATURE` | `0.10` | Low, to keep descriptions literal and repeatable |
| `SYSTEM_PROMPT` | — | The six-section instruction set, including the colour prohibition |

If the layout runs slightly tall or short on your display, two CSS values in
`inject_custom_css()` control the fit: `--chrome` (height reserved for the header bar,
default `118px`) sets the panel height, and the `.stTextArea textarea` rule
(`calc(100vh - 278px)`) sets the editor height. Adjust both by the same amount.

---

## Troubleshooting

| Message | Fix |
|---|---|
| Authentication failed | Key is wrong or expired. Check the sidebar source line, then rotate the key. |
| Rate limit reached | Wait, then retry. NIM free tiers throttle aggressively. |
| PDF support requires PyMuPDF | `pip install pymupdf` |
| PDF export requires reportlab | `pip install reportlab` |
| The uploaded file could not be read | Re-save as PNG or JPG. SVG is not supported — rasterize it first. |
| A colour name appears in the output | Regenerate. If it recurs, lower the temperature to `0.0`. |

---

## Disclaimer

Decision-support tool. Generated descriptions are drafts for qualified attorney review.
They are not legal advice and are not a substitute for professional judgment. Verify every
transcription, element, and geometric term against the mark before filing.
---

## API key

The app resolves a key in this order:

1. the sidebar override field,
2. the `NIM_API_KEY` constant in `app.py`,
3. the `NVIDIA_NIM_API_KEY` environment variable.

The sidebar shows which source is in use. The environment variable is the one to prefer:

```bash
export NVIDIA_NIM_API_KEY="nvapi-…"     # Windows: setx NVIDIA_NIM_API_KEY "nvapi-…"
```

A key committed to source is a key that leaks. If the hardcoded value in `app.py` has ever
been shared, pushed, or pasted anywhere, rotate it at
[build.nvidia.com](https://build.nvidia.com) and clear the constant.

Only vision-capable models work, since the payload carries an image. Both entries in the
model picker qualify.

---

## Using it

**Upload mark** — PNG, JPG, or PDF, up to 10 MB. Multi-page PDFs prompt for a page number
and rasterize that page at 200 DPI in memory.

**⚖️ Legal analysis** — generates the six-section description. The output is editable in
place, and edits flow into both downloads. Download as PDF (formatted, with a review
footer) or as plain `.txt`.

The six sections: mark type, literal elements, graphical/design elements, colour claim,
spatial composition, and the formal "The mark consists of" paragraph.

**🎨 Image processing** — converts the mark to 512×512 grayscale, previews it beside the
original, offers a download, and exposes the base64 string.

| Control | Default | Behaviour |
|---|---|---|
| Export format | **PDF** | PDF, PNG, JPG, or JPEG. PNG is the only format that preserves transparency; the others composite onto white. |
| Keep proportions | **Off** | Off stretches the mark to fill 512×512 exactly. On scales it to fit and centres it on a padded canvas. |

Leaving proportions off distorts non-square marks — a circle becomes an oval. Turn it on
when true geometry matters. This toggle affects the *export* only; the copy sent to the
model always preserves proportions, so the model never describes distorted geometry.

---

## Configuration

Constants sit at the top of `app.py`:

| Constant | Default | Purpose |
|---|---|---|
| `MAX_UPLOAD_MB` | `10.0` | Upload ceiling |
| `PDF_RENDER_DPI` | `200` | Rasterization DPI for PDF input and PDF export |
| `PROCESSED_EDGE` | `512` | Output square edge, and the analysis rendition edge |
| `DEFAULT_EXPORT_FORMAT` | `"PDF"` | Preselected export format |
| `DEFAULT_KEEP_PROPORTIONS` | `False` | Preselected state of the proportions toggle |
| `INLINE_IMAGE_MAX_B64_CHARS` | `170_000` | NIM inline-image cap; larger images are downscaled and re-encoded automatically |
| `DEFAULT_TEMPERATURE` | `0.10` | Low, to keep descriptions literal and repeatable |
| `SYSTEM_PROMPT` | — | The six-section instruction set, including the colour prohibition |

---

## Troubleshooting

| Message | Fix |
|---|---|
| Authentication failed | Key is wrong or expired. Check the sidebar source line, then rotate the key. |
| Rate limit reached | Wait, then retry. NIM free tiers throttle aggressively. |
| PDF support requires PyMuPDF | `pip install pymupdf` |
| PDF export requires reportlab | `pip install reportlab` |
| The uploaded file could not be read | Re-save as PNG or JPG. SVG is not supported — rasterize it first. |
| A colour name appears in the output | Regenerate. If it recurs, lower the temperature to `0.0`. |

---

## Disclaimer

Decision-support tool. Generated descriptions are drafts for qualified attorney review.
They are not legal advice and are not a substitute for professional judgment. Verify every
transcription, element, and geometric term against the mark before filing.
