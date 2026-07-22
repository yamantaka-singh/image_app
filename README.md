# Logo Legal Descriptor

Drafts the "description of the mark" line for a trademark filing from an
uploaded logo, and exports a 512×512 grayscale render of the same file.

## Rotate the old key first

The previous version had a live `nvapi-…` key in the source. Anything committed
to a repo, pasted in a chat, or shared as a file should be treated as public.
Revoke that key in the NVIDIA console and issue a new one before running this.

## Run it

```bash
pip install -r requirements.txt
export NIM_API_KEY="your-new-key"     # Windows: setx NIM_API_KEY "your-new-key"
streamlit run app.py
```

The key is read in this order: `NIM_API_KEY` in the environment, then
`.streamlit/secrets.toml`, then the password field under **Model settings**
(that one lives in session memory only and is gone when the tab closes).

Optional overrides: `NIM_BASE_URL`, `NIM_MODEL`.

## What changed from the first version

**Credentials.** No key in source. Every error message passes through a
redactor that strips `nvapi-…` strings and `Bearer` tokens, so a leaked key
can't surface in a stack trace shown on screen.

**Network.** One pooled `requests.Session` with backoff on 408/409/425/429/5xx,
split connect and read timeouts, and status codes mapped to messages that say
what to do. A 404 now reads "that model does not exist on this endpoint"
instead of "API Error: 404".

**Uploads.** Pillow's decompression-bomb ceiling is enforced, the format is
checked against an allowlist, EXIF rotation is applied, multi-page PDFs get a
page picker, and encrypted PDFs are refused with a readable reason.

**Image pipeline.** Aspect ratio is preserved by default — the old code forced
every logo into a square, so wide wordmarks came out stretched. Decode,
thumbnail, and conversion are cached on a content hash, so typing in the text
box no longer re-decodes a 10 MB PNG on every keystroke.

**The draft.** Edits in the text box are what get downloaded. Previously the
box was decorative: `.txt` and `.pdf` always saved the original model output.
Model preamble ("The mark consists of…") and stray quotes are stripped, and if
the answer runs long the app asks the model to compress it once before falling
back to a word-boundary trim. The old truncation produced exactly 80 characters
on an "under 80" requirement.

**Interface.** Panels are numbered because the work really is a sequence.
Motion is limited to four moments: panels rise on load, ambient light drifts
behind the page, the description reveals word by word, and the character meter
stamps when a draft lands inside the limit. The reveal and the stamp fire once
per draft rather than replaying on every rerun. `prefers-reduced-motion`
disables all of it.

## Not a lawyer

The output is an unreviewed draft. Someone qualified still has to read it
before it goes near a filing.
