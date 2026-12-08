"""Can a small ResNet-50 place-recognition model help the fine-tuned MegaLoc the way BoQ (DINOv2) did, in a smaller
weights file? (2026-12-07.)

Partners: cnn_vpr.py's boqr50 (BoQ with ResNet-50), plus boq (BoQ with DINOv2, the partner of the 612 MB packages)
for reference, both with their published weights and cached descriptors (cnn_vpr.py, gallery_aug.py, vpr.py).
  alone   each partner by itself, on the plain photos or with the 4 gallery crops, for several beta (the softmax scale;
          picking the best on these splits makes that number slightly optimistic)
  paired  each partner's cosine similarity averaged with MegaLoc's, where MegaLoc is fine-tuned on each split's own
          gallery (ft_runs/<prefix>_<split>, mixed with the published weights at --alpha);
          beta 30 as in every MegaLoc package
A gallery photo scores its best stored version; top 5 with softmax(beta * score); galleries are stored int8 as in the
package. Size = network weights in fp16 plus the int8 gallery.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):  python partner_eval.py mlhead --alpha 1
writes vpr_runs/partner_eval_<prefix>.json
"""
import argparse
import csv
import json

import torch
import torch.nn.functional as F
from PIL import Image

import cnn_vpr
import vpr
from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from gallery_aug import VIEWS as VIEW_SPECS
from gallery_aug import int8_roundtrip, make_view

SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]
VIEWS = ["c80", "c65", "l80", "r80"]
PARTNERS = ["boqr50", "boq"]
BETAS = [10, 20, 30, 50, 100]


def summarize(r):
    r["5fold"] = sum(r[f] for f in FOLDS) / 5
    r["holdouts"] = (r["no_cloudy"] + r["no_sunny"]) / 2
    return r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--alpha", type=float, default=1.0)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")

    rows = load_rows()
    n = len(rows)
    ll = latlon(rows)
    xy = to_xy(ll).to(dev)
    masks = {s: (g.to(dev), q.to(dev)) for s, (g, q) in splits(rows).items()}
    every = torch.ones(n, dtype=torch.bool, device=dev)
    with open(vpr.SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)

    def cached(name, key="feats"):
        return F.normalize(torch.load(HERE / "vpr_runs" / name, weights_only=True)[key].to(dev, torch.float32), dim=1)
    part = {k: {"plain": cached(f"feats_{k}_224x224.pt"), **{v: cached(f"feats_{k}_224x224_{v}.pt") for v in VIEWS}}
            for k in PARTNERS}
    part_s = {k: cached(f"feats_{k}_224x224.pt", "sample_feats") for k in PARTNERS}
    part_g = {k: {v: int8_roundtrip(f) for v, f in d.items()} for k, d in part.items()}
    params = {k: sum(q.numel() for q in (vpr.load_vpr(k) if k == "boq" else cnn_vpr.load_cnn(k)).parameters())
              for k in PARTNERS}
    dims = {k: part[k]["plain"].shape[1] for k in PARTNERS}

    def predict(scores, g_mask, beta):
        return to_latlon(predict_xy(scores.double(), xy[g_mask], "mean", 5, beta, None).cpu())

    res = {}
    # alone: the partner by itself (published weights, so the same descriptors for every split)
    for k in PARTNERS:
        for views, tag in (([], "no crops"), (VIEWS, "4 crops")):
            for beta in BETAS:
                r = {}
                for sp in SPLITS:
                    gm, qm = masks[sp]
                    s = torch.stack([part[k]["plain"][qm] @ part_g[k][v][gm].T for v in ["plain"] + views]).amax(0)
                    r[sp] = haversine_m(predict(s, gm, beta), ll[qm.cpu()]).mean().item()
                s = torch.stack([part_s[k] @ part_g[k][v].T for v in ["plain"] + views]).amax(0)
                r["samples"] = haversine_m(predict(s, every, beta), sll).mean().item()
                r["size_mb"] = (2 * params[k] + (1 + len(views)) * n * dims[k]) / 2 ** 20
                res[f"{k} alone, {tag}, beta {beta:g}"] = summarize(r)
        print(f"  {k} alone done", flush=True)

    # paired with the fine-tuned MegaLoc
    photos = {"plain": vpr.load_photos([r["path"] for r in rows], (224, 224), dev)}
    for v in VIEWS:
        photos[v] = torch.empty(n, 3, 224, 224, dtype=torch.uint8, device=dev)
    for i, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for v in VIEWS:
            photos[v][i] = make_view(im, VIEW_SPECS[v])
    sphotos = vpr.load_photos([vpr.SAMPLES / r["file_name"] for r in samp], (224, 224), dev, opener=vpr.pre.load_image)
    net = vpr.load_vpr("megaloc-nolin", dev).eval()
    released = {k: v.clone() for k, v in net.state_dict().items()}
    meg_params = sum(q.numel() for q in net.parameters())

    def load_run(run):
        tuned = torch.load(HERE / "ft_runs" / run / "backbone.pth", map_location=dev, weights_only=True)
        net.load_state_dict({k: (1 - args.alpha) * released[k] + args.alpha * tuned[k] for k in released})
        return {v: vpr.descriptors(net, photos[v]).to(dev, torch.float32) for v in ["plain"] + VIEWS}

    configs = [(f"MegaLoc{' + ' + k if k else ''}, {tag}", k, views)
               for k in [None] + PARTNERS for views, tag in ((VIEWS, "4 crops"), ([], "no crops"))]

    def paired(meg_q, meg_g, part_q, k, views, g_mask):
        sims = []
        for v in ["plain"] + views:
            s = meg_q @ meg_g[v].T
            if k:
                s = (s + part_q[k] @ part_g[k][v][g_mask].T) / 2
            sims.append(s)
        return torch.stack(sims).amax(0)

    pres = {c[0]: {} for c in configs}
    for sp in SPLITS:
        meg = load_run(f"{args.prefix}_{sp}")
        gm, qm = masks[sp]
        meg_g = {v: int8_roundtrip(meg[v][gm]) for v in ["plain"] + VIEWS}
        part_q = {k: part[k]["plain"][qm] for k in PARTNERS}
        for name, k, views in configs:
            s = paired(meg["plain"][qm], meg_g, part_q, k, views, gm)
            pres[name][sp] = haversine_m(predict(s, gm, 30.0), ll[qm.cpu()]).mean().item()
        print(f"  {sp} done", flush=True)
    meg = load_run(f"{args.prefix}_all")
    ms = vpr.descriptors(net, sphotos).to(dev, torch.float32)
    meg_g = {v: int8_roundtrip(meg[v]) for v in ["plain"] + VIEWS}
    for name, k, views in configs:
        s = paired(ms, meg_g, part_s, k, views, every)
        pres[name]["samples"] = haversine_m(predict(s, every, 30.0), sll).mean().item()
    for name, k, views in configs:
        r = summarize(pres[name])
        versions = 1 + len(views)
        r["size_mb"] = (2 * meg_params + versions * n * 16640 + (2 * params[k] + versions * n * dims[k] if k else 0)) / 2 ** 20
        res[name] = r

    print(f"\n{'configuration':44s} {'5-fold':>7s} {'holdouts':>9s} {'samples':>8s} {'size MB':>8s}")
    for k in PARTNERS:
        for tag in ("no crops", "4 crops"):
            best = min(BETAS, key=lambda b: res[f"{k} alone, {tag}, beta {b:g}"]["5fold"])
            r = res[f"{k} alone, {tag}, beta {best:g}"]
            print(f"{k + ' alone, ' + tag + f' (beta {best:g})':44s} {r['5fold']:7.2f} {r['holdouts']:9.2f} "
                  f"{r['samples']:8.2f} {r['size_mb']:8.0f}")
    for name, _, _ in configs:
        r = res[name]
        print(f"{name:44s} {r['5fold']:7.2f} {r['holdouts']:9.2f} {r['samples']:8.2f} {r['size_mb']:8.0f}")
    out = HERE / "vpr_runs" / f"partner_eval_{args.prefix}.json"
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
