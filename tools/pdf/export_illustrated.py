"""Render an illustrated Markdown document (including PNG/JPG/SVG figures) to a tight,
publication-grade PDF using headless Chrome/Edge CSS Paged Media.

Groups adjacent images into compact side-by-side grids so figures sit inline with their
sections without wasting vertical page real estate.
"""
import html
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def find_browser() -> str:
    candidates = [
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError("Chrome or Edge executable not found for illustrated PDF export.")


def inline_fmt(text: str) -> str:
    escaped = html.escape(text)
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", escaped)
    return escaped


def md_to_html(md_text: str, base_dir: Path, title: str) -> str:
    lines = md_text.splitlines()
    blocks: list[str] = []
    i = 0

    def is_img_line(s: str) -> bool:
        return bool(re.match(r"^!\[[^\]]*\]\([^)]+\)\s*$", s.strip()))

    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        # Consecutive image lines -> compact side-by-side figure row (zero wasted whitespace!)
        if is_img_line(line):
            imgs = []
            while i < len(lines) and (is_img_line(lines[i]) or not lines[i].strip()):
                if is_img_line(lines[i]):
                    m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$", lines[i].strip())
                    if m:
                        alt, rel = m.group(1), m.group(2)
                        img_uri = (base_dir / rel).resolve().as_uri()
                        is_svg = rel.lower().endswith(".svg")
                        imgs.append((alt, img_uri, is_svg))
                    i += 1
                else:
                    # Peek ahead: only absorb blank line if next non-blank line is also an image
                    j = i + 1
                    while j < len(lines) and not lines[j].strip():
                        j += 1
                    if j < len(lines) and is_img_line(lines[j]):
                        i = j
                    else:
                        break
            if len(imgs) == 1:
                alt, uri, is_svg = imgs[0]
                cls = "fig-single fig-svg" if is_svg else "fig-single"
                blocks.append(
                    f'<figure class="{cls}"><img src="{uri}" alt="{html.escape(alt)}"/><figcaption>{inline_fmt(alt)}</figcaption></figure>'
                )
            else:
                items = "".join(
                    f'<figure class="fig-cell"><img src="{uri}" alt="{html.escape(alt)}"/><figcaption>{inline_fmt(alt)}</figcaption></figure>'
                    for alt, uri, _ in imgs
                )
                blocks.append(f'<div class="fig-grid cols-{min(len(imgs), 3)}">{items}</div>')
            continue

        # Headings
        hm = re.match(r"^(#{1,3})\s+(.*)$", line)
        if hm:
            lvl = len(hm.group(1))
            blocks.append(f"<h{lvl}>{inline_fmt(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        # Bullet list
        if re.match(r"^[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^[-*]\s+", lines[i].strip()):
                items.append(f"<li>{inline_fmt(re.sub(r'^[-*]\s+', '', lines[i].strip()))}</li>")
                i += 1
            blocks.append("<ul>" + "".join(items) + "</ul>")
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\d+\.\s+", lines[i].strip()):
                items.append(f"<li>{inline_fmt(re.sub(r'^\d+\.\s+', '', lines[i].strip()))}</li>")
                i += 1
            blocks.append("<ol>" + "".join(items) + "</ol>")
            continue

        # Paragraph
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not is_img_line(lines[i]) and not re.match(r"^(#{1,3}\s+|[-*]\s+|\d+\.\s+)", lines[i].strip()):
            para.append(lines[i].strip())
            i += 1
        blocks.append(f"<p>{inline_fmt(' '.join(para))}</p>")

    body = "\n".join(blocks)
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  @page {{
    size: letter;
    margin: 0.38in 0.45in 0.44in 0.45in;
    @bottom-left {{
      content: "{html.escape(title)}";
      font: 8pt Arial, sans-serif;
      color: #64748b;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font: 8pt Arial, sans-serif;
      color: #64748b;
    }}
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Arial, Helvetica, sans-serif;
    font-size: 10pt;
    line-height: 1.42;
    color: #1e293b;
    margin: 0;
  }}
  h1 {{
    font-size: 14.5pt;
    color: #0f172a;
    margin: 0 0 6pt 0;
    padding-bottom: 4pt;
    border-bottom: 1.5pt solid #0284c7;
  }}
  h2 {{
    font-size: 10.6pt;
    color: #0369a1;
    margin: 8pt 0 3.5pt 0;
    break-after: avoid;
  }}
  p {{ margin: 0 0 5pt 0; text-align: left; }}
  ul, ol {{ margin: 0 0 5pt 0; padding-left: 15pt; }}
  li {{ margin: 0 0 2.8pt 0; }}
  code {{
    font-family: Consolas, monospace;
    font-size: 8pt;
    background: #f1f5f9;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
    color: #0f172a;
  }}
  figure {{
    margin: 4pt auto 6pt auto;
    padding: 3.5pt;
    background: #f8fafc;
    border: 0.6pt solid #cbd5e1;
    border-radius: 4pt;
    break-inside: avoid;
    text-align: center;
  }}
  .fig-single {{
    width: fit-content;
    max-width: 100%;
  }}
  .fig-single img {{
    display: block;
    margin: 0 auto;
    max-width: 100%;
    max-height: 2.65in;
    width: auto;
    height: auto;
    border-radius: 2pt;
  }}
  .fig-svg {{
    width: 100%;
  }}
  .fig-svg img {{
    max-height: 1.78in;
    width: 100%;
  }}
  .fig-grid {{
    display: grid;
    gap: 6pt;
    margin: 4pt 0 6pt 0;
    break-inside: avoid;
  }}
  .fig-grid.cols-2 {{ grid-template-columns: 1fr 1fr; }}
  .fig-grid.cols-3 {{ grid-template-columns: 1fr 1fr 1fr; }}
  .fig-cell {{
    margin: 0;
    padding: 3.5pt;
    width: 100%;
  }}
  .fig-cell img {{
    display: block;
    margin: 0 auto;
    max-width: 100%;
    max-height: 1.72in;
    width: auto;
    height: auto;
    border-radius: 2pt;
  }}
  figcaption {{
    margin-top: 2.5pt;
    font-size: 7.4pt;
    line-height: 1.22;
    color: #475569;
  }}
</style>
</head>
<body>
{body}
</body>
</html>"""


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python tools/pdf/export_illustrated.py <markdown_path>")
        return 1
    md_path = Path(sys.argv[1]).resolve()
    pdf_path = md_path.with_suffix(".pdf")
    source = md_path.read_text(encoding="utf-8")
    title = next((line[2:].strip() for line in source.splitlines() if line.startswith("# ")), md_path.stem)
    html_str = md_to_html(source, md_path.parent, title)
    browser = find_browser()

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html_str)
        tmp_html = Path(tf.name)

    try:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            tmp_html.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if res.returncode != 0 or not pdf_path.exists():
            print("PDF export failed:", res.stderr or res.stdout)
            return 1
        print(f"Exported illustrated PDF: {pdf_path} ({pdf_path.stat().st_size:,} bytes)")
        return 0
    finally:
        tmp_html.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
