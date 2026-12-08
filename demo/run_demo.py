"""Video demo: the final model predicting on a few validation photos.

It runs the packaged model through the leaderboard interface (preprocess.prepare_data -> model.get_model() ->
model.predict) on CPU, prints the predicted and true coordinates with the error in metres, and saves one figure per
photo: the test photo, its 3 most similar gallery photos, and a map with the true and the predicted location.

Use the fold-0 copy of the final model (megaloc_head_224_crops4_fold0), not the submitted package. The submitted
package holds every one of our photos in its gallery, so it would find each demo photo itself and report about 0 m.
The fold-0 copy was trained on dataset/train only and its gallery is dataset/train only, so the dataset/val photos
are new to it.

Usage (Python with torch, torchvision, pandas and pillow, the packages the model itself needs):
    python -B run_demo.py --package megaloc_head_224_crops4_fold0 --dataset dataset
    python -B run_demo.py --package ... --dataset ... --photos cloudy_A_P030_V8.jpg sunny_B_P022_V4.jpg

--package  folder with model.py, preprocess.py and model.pth
--dataset  folder with train/ and val/ (our Hugging Face dataset), each with metadata.csv
--out      folder for demo_photos.csv and the figures (default: demo_out next to this script)
"""
import argparse
import importlib.util
import math
import sys
import time
from pathlib import Path

import pandas as pd
import torch

# Fold-0 validation photos: three accurate predictions and one failure.
DEFAULT_PHOTOS = ["1121_C_P001_V7.jpg", "cloudy_B_P020_V1.jpg", "cloudy_A_P030_V8.jpg", "cloudy_B_P020_V4.jpg"]


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def haversine(a, b, r=6_371_000.0):
    """Distance in metres between two (lat, lon) pairs in degrees: the leaderboard metric."""
    la1, lo1, la2, lo2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * r * math.asin(math.sqrt(h))


def to_metres(lat, lon, lat0, lon0):
    """East and north offsets in metres from (lat0, lon0); accurate to centimetres over one block."""
    north = (lat - lat0) * math.pi / 180 * 6_371_000.0
    east = (lon - lon0) * math.pi / 180 * 6_371_000.0 * math.cos(math.radians(lat0))
    return east, north


def top_matches(pkg, pre, net, path):
    """The gallery photos behind one prediction: index, similarity, weight (same arithmetic as the model)."""
    x = pre.get_inference_transform()(pre.load_image(path)).unsqueeze(0)
    with torch.no_grad():
        q = net.nets[0](x)
        per_version = torch.stack([(q @ net.gallery_feats0[v].float().T * net.gallery_inv_norm0[v])[0]
                                   for v in range(len(pkg.VIEWS))])
        best = per_version.max(0).values  # a gallery photo scores with its best version
        top = best.topk(pkg.TOP_K)
        weights = torch.softmax(pkg.BETA * top.values.double(), 0)
    return top.indices.tolist(), top.values.tolist(), weights.tolist()


def font(size, bold=False):
    from PIL import ImageFont
    names = (["arialbd.ttf", "Arial Bold.ttf", "DejaVuSans-Bold.ttf"] if bold else []) +         ["arial.ttf", "Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_figure(out, query_path, query_name, truth, pred, error, gallery, train_dir, idx, sims, weights):
    """Query photo, its 3 most similar gallery photos, and a map of the block with the truth and the prediction."""
    from PIL import Image, ImageDraw, ImageOps
    PW, PH, GAP, TOP, MAP = 390, 520, 24, 96, 640  # photo size, gap, title height, map size
    W, H = 4 * PW + MAP + 6 * GAP, TOP + max(PH, MAP) + GAP
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    GREEN, RED, BLUE, GREY = (34, 139, 34), (200, 30, 30), (31, 119, 180), (110, 110, 110)

    def photo(k, path, line1, line2, colour):
        x = GAP + k * (PW + GAP)
        im = ImageOps.fit(ImageOps.exif_transpose(Image.open(path)).convert("RGB"), (PW, PH))
        canvas.paste(im, (x, TOP))
        d.text((x, 22), line1, font=font(26, True), fill=colour)
        d.text((x, 58), line2, font=font(22), fill=GREY)

    photo(0, query_path, "Test photo", query_name, "black")
    for j in range(3):
        g = gallery.iloc[idx[j]]
        dist = haversine(truth, (g["Latitude"], g["Longitude"]))
        photo(j + 1, train_dir / g["file_name"], f"Match {j + 1}: weight {weights[j]:.2f}",
              f"similarity {sims[j]:.2f}, {dist:.0f} m from truth", BLUE)

    # Map: every gallery photo in grey, the 5 matches in blue, the truth as a green dot, the prediction as a red cross.
    lat0, lon0 = gallery["Latitude"].mean(), gallery["Longitude"].mean()
    pts = [to_metres(la, lo, lat0, lon0) for la, lo in zip(gallery["Latitude"], gallery["Longitude"])]
    tx, ty = to_metres(truth[0], truth[1], lat0, lon0)
    px, py = to_metres(pred[0], pred[1], lat0, lon0)
    xs, ys = [q[0] for q in pts] + [tx, px], [q[1] for q in pts] + [ty, py]
    span = max(max(xs) - min(xs), max(ys) - min(ys)) * 1.08
    cx, cy = (max(xs) + min(xs)) / 2, (max(ys) + min(ys)) / 2
    x0, y0 = 4 * PW + 5 * GAP, TOP
    scale = MAP / span

    def xy(e, nn):  # metres east / north -> pixels (north is up)
        return x0 + MAP / 2 + (e - cx) * scale, y0 + MAP / 2 - (nn - cy) * scale

    d.rectangle([x0, y0, x0 + MAP, y0 + MAP], outline=(170, 170, 170), width=2)
    for e, nn in pts:
        u, v = xy(e, nn)
        d.ellipse([u - 3, v - 3, u + 3, v + 3], fill=(190, 190, 190))
    for i in idx:
        u, v = xy(*pts[i])
        d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=BLUE, width=3)
    (u1, v1), (u2, v2) = xy(tx, ty), xy(px, py)
    d.line([u1, v1, u2, v2], fill=RED, width=3)
    d.ellipse([u1 - 11, v1 - 11, u1 + 11, v1 + 11], fill=GREEN, outline="white", width=2)
    d.line([u2 - 11, v2 - 11, u2 + 11, v2 + 11], fill=RED, width=6)
    d.line([u2 - 11, v2 + 11, u2 + 11, v2 - 11], fill=RED, width=6)
    bar = 50 * scale  # 50 m scale bar
    d.line([x0 + 20, y0 + MAP - 24, x0 + 20 + bar, y0 + MAP - 24], fill="black", width=4)
    d.text((x0 + 28 + bar, y0 + MAP - 38), "50 m", font=font(22), fill="black")
    d.text((x0, 16), f"Error {error:.1f} m", font=font(34, True), fill=GREEN if error < 15 else RED)
    lx = x0 + 250
    for k, (label, colour) in enumerate([("true location", GREEN), ("prediction", RED), ("5 most similar photos", BLUE)]):
        d.text((lx + (k % 2) * 190, 14 + (k // 2) * 28), label, font=font(20), fill=colour)
    d.text((x0 + 8, y0 + 8), "grey: our gallery photos, north up", font=font(18), fill=GREY)
    canvas.save(out)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", required=True, type=Path)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--photos", nargs="*", default=DEFAULT_PHOTOS)
    ap.add_argument("--out", type=Path, default=here / "demo_out")
    args = ap.parse_args()
    val_dir, train_dir = args.dataset / "val", args.dataset / "train"
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. A CSV in the leaderboard's format: one row per photo.
    meta = pd.read_csv(val_dir / "metadata.csv").set_index("file_name")
    rows = [{"file_name": str((val_dir / n).resolve()), "Latitude": meta.loc[n, "Latitude"],
             "Longitude": meta.loc[n, "Longitude"]} for n in args.photos]
    csv_path = args.out / "demo_photos.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    # 2. The same three calls the leaderboard makes, on CPU.
    pre = load_module(args.package / "preprocess.py", "demo_preprocess")
    pkg = load_module(args.package / "model.py", "demo_model")
    t = time.time()
    X, y = pre.prepare_data(str(csv_path))
    model = pkg.Model(device="cpu")
    print(f"model and weights loaded in {time.time() - t:.1f} s; input batch {tuple(X.shape)}")
    t = time.time()
    preds = model.predict(X)
    seconds = time.time() - t
    print(f"{len(preds)} photos predicted in {seconds:.1f} s on CPU ({1000 * seconds / len(preds):.0f} ms per photo)\n")

    # 3. Predicted against true coordinates. Errors are computed in float64: float32 keeps latitude and longitude
    #    only to about half a metre.
    truth = [(float(r["Latitude"]), float(r["Longitude"])) for r in rows]
    errors = [haversine(tr, (float(p[0]), float(p[1]))) for tr, p in zip(truth, preds)]
    print(f"{'photo':<24}{'true lat, lon':<26}{'predicted lat, lon':<26}{'error':>8}")
    for n, tr, p, e in zip(args.photos, truth, preds, errors):
        print(f"{n:<24}{tr[0]:.6f}, {tr[1]:.6f}    {float(p[0]):.6f}, {float(p[1]):.6f}    {e:6.1f} m")
    print(f"\nmean error over these {len(errors)} photos: {sum(errors) / len(errors):.1f} m")

    # 4. One figure per photo, drawn with Pillow only (skipped without dataset/train).
    if not (train_dir / "metadata.csv").exists():
        print(f"{train_dir} not found: no figures written")
        return
    gallery = pd.read_csv(train_dir / "metadata.csv")
    net = model.model.eval()
    assert len(gallery) == net.gallery_latlon.shape[0], "dataset/train does not match the package's gallery"
    for n, tr, p, e in zip(args.photos, truth, preds, errors):
        idx, sims, weights = top_matches(pkg, pre, net, val_dir / n)
        out = args.out / f"demo_{Path(n).stem}.png"
        draw_figure(out, val_dir / n, n, tr, (float(p[0]), float(p[1])), e, gallery, train_dir, idx, sims, weights)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
