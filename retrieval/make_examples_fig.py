"""Report figure: two fold-0 validation photos with the final model's 3 most similar gallery photos (fold-0 copy of
megaloc_head_224_crops4, gallery = dataset/train), their softmax weights and their distance from the true spot.
Numbers from explain_knn.py (12-08). Output: fig_examples.jpg next to this script.

Usage (inside retrieval/):  python make_examples_fig.py
Needs the photos in ../dataset and the fonts Arial and Arial Bold (arial.ttf, arialbd.ttf; Pillow looks them up by name
in the system's font folders).
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent  # retrieval/
DATA = HERE.parent / "dataset"
OUT = HERE / "fig_examples.jpg"
GROUPS = [
    ("(a) Correct: the weighted mean lands 1.0 m from the true spot",
     ("val", "1121_C_P001_V7.jpg"),
     [("cloudy_A_P023_V2.jpg", 0.525, 8.9), ("1121_C_P004_V8.jpg", 0.216, 27.2), ("sunny_A_P023_V2.jpg", 0.203, 9.0)],
     "1.0 m error", False),
    ("(b) Wrong place: all matches come from another area, 72.2 m off",
     ("val", "cloudy_B_P020_V4.jpg"),
     [("1121_A_P003_V2.jpg", 0.533, 81.5), ("1121_A_P007_V3.jpg", 0.213, 62.5), ("1121_A_P022_V5.jpg", 0.093, 65.2)],
     "72.2 m error", True),
]
T, GAP, GROUP_GAP, HEAD, LAB = 300, 8, 48, 62, 92  # thumb size, gaps, header and label heights (px)
BLUE, RED, GREY, INK = (1, 31, 91), (153, 0, 0), (160, 160, 160), (25, 25, 25)
font = ImageFont.truetype("arial.ttf", 34)
bold = ImageFont.truetype("arialbd.ttf", 36)


def thumb(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return im.resize((T - 8, T - 8), Image.LANCZOS)


n_per = 4
width = 2 * (n_per * T + (n_per - 1) * GAP) + GROUP_GAP
canvas = Image.new("RGB", (width, HEAD + T + LAB), "white")
draw = ImageDraw.Draw(canvas)
x0 = 0
for title, (qsplit, qfile), matches, qlabel, wrong in GROUPS:
    draw.text((x0 + 2, 8), title, font=bold, fill=INK)
    items = [(DATA / qsplit / qfile, BLUE, "query", qlabel)]
    items += [(DATA / "train" / f, RED if wrong else GREY, f"#{k} weight {w:.2f}", f"{d:.1f} m away")
              for k, (f, w, d) in enumerate(matches, 1)]
    for j, (path, colour, line1, line2) in enumerate(items):
        x = x0 + j * (T + GAP)
        draw.rectangle([x, HEAD, x + T - 1, HEAD + T - 1], fill=colour)
        canvas.paste(thumb(path), (x + 4, HEAD + 4))
        draw.text((x + 4, HEAD + T + 6), line1, font=font, fill=INK)
        draw.text((x + 4, HEAD + T + 48), line2, font=font, fill=INK)
    x0 += n_per * T + (n_per - 1) * GAP + GROUP_GAP
canvas.save(OUT, quality=90)
print(OUT, canvas.size, OUT.stat().st_size)
