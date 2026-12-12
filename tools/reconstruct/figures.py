"""Figure panels for docs/poster-reconstruction-runs.md.

Each panel is a grid of held-out views: one row per run, one column per held-out
camera. Images narrower than the panel cell are enlarged with nearest-neighbour
sampling. Run from the repository root:

    python -I tools/reconstruct/figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "pdf" / ".deps"))
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

OUT = ROOT / "tools" / "reconstruct" / "output"
FIG = ROOT / "docs" / "figures" / "poster-reconstruction"
VIEWS = ["7", "15", "23", "31", "39", "47"]
CELL = (135, 240)
LABEL_W, HEAD_H, GAP = 56, 30, 4
FONT = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)

RUNS = {
    "A": "poster-demo-result",
    "B": "rp-320-legacy",
    "C": "rp-320-legacy-depth",
    "D": "rp-320-zncc-depth",
    "E": "rp-320-fused",
    "F": "rp-320-fused-r25",
    "G": "rp-320-fused-coarse",
    "H": "rp-320-fused-agree0",
    "I": "fsweep-320/charts-v2",
    "J": "fsweep-320/charts-v2-r25",
    "K": "fsweep-320/charts-v2-coarse",
    "L": "fsweep-320/charts-v2-agree0",
}


def panel(rows, name):
    """rows: list of (label, [image paths per view])."""
    w = LABEL_W + len(VIEWS) * (CELL[0] + GAP)
    h = HEAD_H + len(rows) * (CELL[1] + GAP)
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    for c, view in enumerate(VIEWS):
        draw.text((LABEL_W + c * (CELL[0] + GAP) + CELL[0] // 2, HEAD_H // 2), f"view {view}", fill="black", font=FONT, anchor="mm")
    for r, (label, paths) in enumerate(rows):
        y = HEAD_H + r * (CELL[1] + GAP)
        draw.text((LABEL_W // 2, y + CELL[1] // 2), label, fill="black", font=FONT, anchor="mm")
        for c, path in enumerate(paths):
            tile = Image.open(path).convert("RGB").resize(CELL, Image.NEAREST)
            img.paste(tile, (LABEL_W + c * (CELL[0] + GAP), y))
    FIG.mkdir(parents=True, exist_ok=True)
    img.save(FIG / name, optimize=True)


def files(run, kind):
    return [OUT / RUNS[run] / f"{kind}-{i}.png" for i in range(len(VIEWS))]


panel([("Target", files("I", "target"))], "fig1-targets.png")
panel([(k, files(k, "held-out")) for k in "ABCD"], "fig2-patch-renders.png")
panel([(k, files(k, "held-out")) for k in "EFGH"], "fig3-fused-renders.png")
panel([(k, files(k, "held-out")) for k in "IJKL"], "fig4-fused-chart-renders.png")
panel([(k, files(k, "coverage")) for k in "ACDEH"], "fig5-coverage.png")
print("\n".join(str(p.relative_to(ROOT)) for p in sorted(FIG.glob("*.png"))))
