"""Gallery crops for retrieval with MegaLoc + BoQ at 224x224, both networks with their published weights (inference
only): the experiment behind the 4-crop gallery of our packages and behind the 6-crop variant we tried.

Every gallery photo is stored as itself plus fixed crops of it: zoomed in, or zoomed in and turned a little left or
right. Each crop is cut from the stored photo (short side 448) and resized to 224x224 the same way as the plain photo,
so nothing is upsampled. A gallery photo's similarity is the best over its stored versions (the average of the two
networks' cosine similarities); the queries stay the plain 224x224 photos; the top 5 photos are averaged with
softmax(30 * similarity) weights.

Prints the 5-fold, holdout and 10-sample errors of
  plain photos only
  4 crops   c80 c65 l80 r80          the gallery of our packages
  6 crops   the same plus l50 r50    two more crops at 2x zoom (the report's Model Evaluation: 0.29 m better on 5-fold)
The crops' descriptors are cached in vpr_runs/feats_<model>_224x224_<view>.pt (fp16); the plain photos' come from
vpr_runs/feats_<model>_224x224.pt (vpr.py --save-feats). The other scripts import the crop definitions (VIEWS),
make_view and int8_roundtrip from here.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python gallery_aug.py
  python gallery_aug.py --int8   # gallery descriptors stored as int8 (one scale each), as in the packages
"""
import argparse
import csv

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import vpr
from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from vpr import SAMPLES, SPLITS

MODELS = ["megaloc-nolin", "boq"]
HW = (224, 224)
VIEWS = {  # box = (left, top, right, bottom) as fractions of the photo; the crops keep the photo's 3:4 shape
    "c80": dict(box=(0.1, 0.1, 0.9, 0.9)),  # zoomed in 1.25x
    "c65": dict(box=(0.175, 0.175, 0.825, 0.825)),  # zoomed in 1.5x
    "l80": dict(box=(0.0, 0.1, 0.8, 0.9)),  # zoomed in 1.25x and turned a little left
    "r80": dict(box=(0.2, 0.1, 1.0, 0.9)),  # ... and a little right
    "l50": dict(box=(0.0, 0.25, 0.5, 0.75)),  # zoomed in 2x, turned to the photo's left edge
    "r50": dict(box=(0.5, 0.25, 1.0, 0.75)),  # ... and to its right edge
}
CROPS4 = ["c80", "c65", "l80", "r80"]
CROPS6 = CROPS4 + ["l50", "r50"]


def make_view(im, spec):
    """PIL photo -> uint8 [3, 224, 224]: the crop spec["box"] of the photo, resized to 224 x 224."""
    if "box" in spec:
        l, t, r, b = spec["box"]
        im = im.crop((round(l * im.width), round(t * im.height), round(r * im.width), round(b * im.height)))
    return torch.from_numpy(np.asarray(im.resize(HW[::-1], Image.BILINEAR)).copy()).permute(2, 0, 1)


def int8_roundtrip(f):
    """Descriptors stored as int8 with one scale per descriptor, read back as float."""
    scale = f.abs().amax(1, keepdim=True) / 127
    return F.normalize((f / scale).round().clamp(-127, 127) * scale, dim=1)


def cache(model, view):
    return HERE / "vpr_runs" / f"feats_{model}_224x224_{view}.pt"


@torch.no_grad()
def compute_views(rows, dev):
    todo = [v for v in VIEWS if not all(cache(m, v).exists() for m in MODELS)]
    if not todo:
        return
    photos = {v: torch.empty(len(rows), 3, *HW, dtype=torch.uint8, device=dev) for v in todo}
    for i, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for v in todo:
            photos[v][i] = make_view(im, VIEWS[v])
    for m in MODELS:
        net = vpr.load_vpr(m, dev).eval()
        for v in todo:
            f = vpr.descriptors(net, photos[v])
            torch.save({"files": [r["file_name"] for r in rows], "feats": f.half()}, cache(m, v))
            print(f"computed {m} {v}", flush=True)
        del net
        torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--int8", action="store_true", help="store the gallery descriptors (plain photos and crops) as int8")
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    rows = load_rows()
    compute_views(rows, dev)

    ll = latlon(rows)
    xy = to_xy(ll).to(dev)
    masks = {s: (g.to(dev), q.to(dev)) for s, (g, q) in splits(rows).items()}
    with open(SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)

    base, sbase = [], []
    for m in MODELS:
        d = torch.load(HERE / "vpr_runs" / f"feats_{m}_224x224.pt", weights_only=True)
        base.append(F.normalize(d["feats"].to(dev, torch.float32), dim=1))
        sbase.append(F.normalize(d["sample_feats"].to(dev, torch.float32), dim=1))
    views = {v: [F.normalize(torch.load(cache(m, v), weights_only=True)["feats"].to(dev, torch.float32), dim=1)
                 for m in MODELS] for v in VIEWS}
    gallery = [int8_roundtrip(f) for f in base] if args.int8 else base  # the queries stay float
    if args.int8:
        views = {v: [int8_roundtrip(f) for f in fs] for v, fs in views.items()}

    def run(crops, beta=30.0):
        r = {}
        for sp in SPLITS + ["samples"]:
            if sp == "samples":
                Q, gsel, truth = sbase, torch.ones(len(rows), dtype=torch.bool, device=dev), sll
            else:
                gm, qm = masks[sp]
                Q, gsel, truth = [f[qm] for f in base], gm, ll[qm.cpu()]
            sims = [sum(q @ g[gsel].T for q, g in zip(Q, src)) / len(src) for src in [gallery] + [views[v] for v in crops]]
            s = torch.stack(sims).amax(0)  # a gallery photo scores its best version
            pred = to_latlon(predict_xy(s.double(), xy[gsel], "mean", 5, beta, None).cpu())
            r[sp] = haversine_m(pred, truth).mean().item()
        return r

    for tag, crops in (("plain photos only", []), ("4 crops: " + " ".join(CROPS4), CROPS4),
                       ("6 crops: " + " ".join(CROPS6), CROPS6)):
        r = run(crops)
        print(f"{tag:32s} 5-fold {sum(r[f] for f in FOLDS) / 5:6.2f}  holdouts {(r['no_cloudy'] + r['no_sunny']) / 2:5.2f}"
              f"  samples {r['samples']:6.2f}   folds " + " ".join(f"{r[f]:6.2f}" for f in FOLDS), flush=True)


if __name__ == "__main__":
    main()
