# Reusable Markdown-to-PDF exporter

Creates a companion PDF beside each Markdown source. Use for research notes, proposals, technical reports, and other documents intended to be shared. Markdown remains the editable source; rerun after edits to keep the PDF current.

## Setup

From the repository root:

```sh
python -m pip install --target tools/pdf/.deps -r tools/pdf/requirements.txt
```

Dependencies are isolated in an ignored directory, with pinned versions. The exporter no longer depends on a temporary script or temporary installed packages. It defaults to Windows Arial and Consolas fonts; `--font-dir` can point to another directory containing the same font files (`arial.ttf`, `arialbd.ttf`, `ariali.ttf`, `arialbi.ttf`, `consola.ttf`). Fonts are embedded in the PDF.

## Export

```sh
npm run docs:pdf -- docs/reconstruction-to-ares.md
npm run docs:pdf -- docs/reconstruction-to-ares.md tools/reconstruct/README.md
python tools/pdf/export.py "docs/reconstruction-*.md"
```

Explicit paths and quoted glob patterns work. Each PDF uses the source basename, so `docs/example.md` produces `docs/example.pdf`. Existing companion PDFs are replaced on rerun. No Markdown sources are modified.

The exporter formats headings, paragraphs, lists, tables with repeating headers, fenced code, inline emphasis and external links. Pages include the source name and page number. Long code lines wrap to fit the page. Local Markdown links appear as colored text; external HTTP(S) links remain clickable.

After generation it checks that the PDF can be parsed, every page contains extractable text, and the extracted text length is plausible compared with the source. These are content smoke checks, not a substitute for visual inspection of complex layouts.

## Limits

This is a text-document exporter, not a full browser renderer. It rejects embedded images and Mermaid diagrams rather than silently dropping figures. For illustrated documents, use a browser/Pandoc workflow with the required image/diagram rendering. Raw HTML, math typesetting, custom CSS and deeply nested layouts are not supported. Review complicated tables before sharing.

The repository's `AGENTS.md` records the user's preference: create or refresh companion PDFs for documents intended to show, share, or present.

## Illustrated documents

Use `python tools/pdf/export_illustrated.py docs/ares-technology-overview.md` for documents containing PNG, JPEG, or SVG figures. This renderer uses installed Chrome or Edge and preserves figure captions. It supports headings, paragraphs, and simple lists; use the text exporter for tables. Inspect every generated page for figure readability and page breaks.
