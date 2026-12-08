"""DINOv2 with a regression head that outputs the coordinates directly (parametric regression), as a comparison with
the k-nearest-neighbour regression on the same features. 224 x 224 input, like every version.

The head is one linear layer on the class token and the mean patch token side by side (1,536 numbers). It predicts the
photo's position in metres east / north, standardised with the training photos' mean and standard deviation (the
course baseline standardises latitude and longitude the same way); the loss is MSE on those standardised coordinates.
The DINOv2 release stays frozen (a linear probe): the head is fitted on the descriptors of each training photo and 4
augmented copies of it (AdamW, 100 epochs).
Every split trains only on its own training photos; the course's 10 samples use the head trained on all 1,696 photos.
"mean pred." is the trivial predictor (every query gets the training photos' mean position), for scale.

Usage (inside CIS5190_519_Dataset/retrieval):  python dinov2_regress.py
"""
import argparse
import csv
import json
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import vpr
from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from train import MEAN, STD, augment, load_backbone, load_images

SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hw", default="224x224")
    p.add_argument("--head-lr", type=float, default=1e-3, help="learning rate of the regression head")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    hw = tuple(int(v) for v in args.hw.split("x"))

    rows = load_rows()
    ll = latlon(rows)
    xy = to_xy(ll)  # float64 metres east / north
    masks = splits(rows)
    src, clean = load_images(rows, dev, hw)
    with open(vpr.SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)
    sclean = torch.stack([torch.from_numpy(np.asarray(vpr.pre.load_image(vpr.SAMPLES / r["file_name"])
                                                      .resize(hw[::-1], Image.BILINEAR)).copy()).permute(2, 0, 1)
                          for r in samp]).to(dev)
    mean, std = torch.tensor(MEAN, device=dev).view(3, 1, 1), torch.tensor(STD, device=dev).view(3, 1, 1)

    def feats(net, x):
        cls, mtok = net(x)
        return torch.cat([cls, mtok], 1).float()

    @torch.no_grad()
    def describe(net, imgs):
        out = []
        for i in range(0, len(imgs), 64):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out.append(feats(net, (imgs[i:i + 64].float().div(255) - mean) / std))
        return torch.cat(out).float()

    def run(split):
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        if split == "all":
            tr, qm = torch.arange(len(rows)), None
        else:
            gm, qm = masks[split]
            tr = torch.nonzero(gm).squeeze(1)
        mu, sd = xy[tr].mean(0), xy[tr].std(0)
        target = ((xy - mu) / sd).float().to(dev)
        net = load_backbone("vitb14").to(dev).eval().requires_grad_(False)
        head = torch.nn.Linear(1536, 2).to(dev)
        torch.nn.init.zeros_(head.weight)
        torch.nn.init.zeros_(head.bias)
        t0 = time.time()
        fx, fy = [describe(net, clean[tr.to(dev)])], [target[tr.to(dev)]]
        with torch.no_grad():
            for _ in range(4):
                for i in range(0, len(tr), 64):
                    idx = tr[i:i + 64].tolist()
                    x = torch.stack([augment(src[j], mean, std, hw) for j in idx])
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        fx.append(feats(net, x))
                    fy.append(target[idx])
        fx, fy = torch.cat(fx), torch.cat(fy)
        opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=1e-4)
        for _ in range(100):
            perm = torch.randperm(len(fx), device=dev)
            for i in range(0, len(fx), 256):
                b = perm[i:i + 256]
                loss = F.mse_loss(head(fx[b]), fy[b])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        net.eval()

        def predict(imgs):
            with torch.no_grad():
                z = head(describe(net, imgs)).double().cpu()
            return to_latlon(z * sd + mu)

        out = {"minutes": round((time.time() - t0) / 60, 2)}
        if qm is None:
            out["samples"] = haversine_m(predict(sclean), sll).mean().item()
            out["samples_mean_predictor"] = haversine_m(to_latlon(mu.expand(len(samp), 2)), sll).mean().item()
        else:
            q = torch.nonzero(qm).squeeze(1)
            err = haversine_m(predict(clean[q.to(dev)]), ll[q])
            out.update(mean=err.mean().item(), median=err.median().item(), over50=(err > 50).float().mean().item(),
                       mean_predictor=haversine_m(to_latlon(mu.expand(len(q), 2)), ll[q]).mean().item())
        return out

    res = {"linear": {}}
    for split in SPLITS + ["all"]:
        res["linear"][split] = run(split)
        r = res["linear"][split]
        print(f"{'linear':8s} {split:10s} " + (f"mean {r['mean']:6.2f} m  median {r['median']:6.2f} m  >50 m "
              f"{100 * r['over50']:4.1f}%  (mean predictor {r['mean_predictor']:6.2f} m)" if "mean" in r else
              f"10 samples {r['samples']:6.2f} m  (mean predictor {r['samples_mean_predictor']:6.2f} m)")
              + f"  {r['minutes']:.1f} min", flush=True)
    print(f"\n{'mode':10s} {'5-fold':>7s} {'holdouts':>9s} {'samples':>8s}")
    for mode, r in res.items():
        five = sum(r[f]["mean"] for f in FOLDS) / 5
        hold = (r["no_cloudy"]["mean"] + r["no_sunny"]["mean"]) / 2
        print(f"{mode:10s} {five:7.2f} {hold:9.2f} {r['all']['samples']:8.2f}")
    r0 = next(iter(res.values()))
    print(f"{'mean pred.':10s} {sum(r0[f]['mean_predictor'] for f in FOLDS) / 5:7.2f} "
          f"{(r0['no_cloudy']['mean_predictor'] + r0['no_sunny']['mean_predictor']) / 2:9.2f} "
          f"{r0['all']['samples_mean_predictor']:8.2f}")
    with open(HERE / "vpr_runs" / "dinov2_regress.json", "w", encoding="utf-8") as fh:
        json.dump({"args": vars(args), "results": res}, fh, indent=1)


if __name__ == "__main__":
    main()
