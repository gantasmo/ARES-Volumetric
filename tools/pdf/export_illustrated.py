"""Markdown with images -> PDF through headless Chrome.

Usage (repository root):
    python -I tools/pdf/export_illustrated.py docs/<name>.md [--landscape]

The Markdown is rendered with markdown-it-py (GFM tables) into a temporary HTML
file beside the source, so relative image paths resolve, and Chrome prints it.
The text-only exporter (export.py) remains the tool for documents without figures.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "pdf" / ".deps"))
from markdown_it import MarkdownIt  # noqa: E402
from pypdf import PdfReader  # noqa: E402

CHROME = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

CSS = """
@page { size: A4 %(orient)s; margin: 16mm 14mm 18mm 14mm; }
body { font-family: Arial, sans-serif; font-size: 10pt; line-height: 1.42; color: #111; }
h1 { font-size: 16pt; margin: 0 0 6pt; }
h2 { font-size: 12.5pt; margin: 14pt 0 4pt; page-break-after: avoid; }
h3 { font-size: 11pt; margin: 10pt 0 3pt; page-break-after: avoid; }
p, li { margin: 0 0 6pt; }
code { font-family: Consolas, monospace; font-size: 8.6pt; }
table { border-collapse: collapse; width: 100%%; margin: 4pt 0 10pt; font-size: 7.2pt; page-break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #999; padding: 2pt 3pt; vertical-align: top; }
th { border-bottom: 1pt solid #333; text-align: left; }
td code { font-size: 6.8pt; }
img { display: block; max-width: 100%%; max-height: 225mm; margin: 6pt auto 2pt; }
p:has(> img) { page-break-inside: avoid; page-break-after: avoid; }
"""


def main():
    src = Path(sys.argv[1]).resolve()
    orient = "landscape" if "--landscape" in sys.argv else "portrait"
    md = MarkdownIt("commonmark").enable("table")
    html = f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS % {'orient': orient}}</style></head><body>{md.render(src.read_text(encoding='utf-8'))}</body></html>"
    tmp = src.with_suffix(".print.html")
    pdf = src.with_suffix(".pdf")
    tmp.write_text(html, encoding="utf-8")
    try:
        chrome = next(c for c in CHROME if Path(c).exists())
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", tmp.as_uri()], check=True, capture_output=True, timeout=180)
    finally:
        tmp.unlink(missing_ok=True)
    reader = PdfReader(str(pdf))
    images = sum(len(page.images) for page in reader.pages)
    print(f"{pdf.relative_to(ROOT)}: {len(reader.pages)} pages, {pdf.stat().st_size:,} bytes, {images} embedded images")


if __name__ == "__main__":
    main()
