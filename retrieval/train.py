"""Train a retrieval model on our photos so that photos taken near each other get similar descriptors (README step 3:
DINOv2; step 5: MegaLoc's aggregation head, the final model).

With the default --model dinov2 (the DINOv2 release) the descriptor and the prediction rule stay exactly the DINOv2
package's (class token + mean patch token, each normalised, side by side; the top 5 gallery photos averaged with
softmax(100 * cosine) weights), so a fine-tuned backbone drops into build_submission.py unchanged (--weights).

Loss: a soft-label kNN loss over the gallery ("soft NCA", NCA = neighbourhood component analysis). Every gallery photo is
its own class. For an augmented training photo i,
    p_j = softmax_j(beta * cos(f_i, g_j))
over the other training photos j, where g_j are clean (unaugmented) descriptors recomputed at the start of each epoch.
The photos taken at the same station in the same visit (same session, device and station: the other directions, shot
in the same minute with the same light and sky) are left out, because matching them would be a shortcut that the test
photos, taken on another day, cannot use. The loss is
    -log sum_j p_j * exp(-d_ij / tau)            d_ij = metres between photo i and photo j
If the probability sits on one photo at distance d the loss is d / tau, so this is the matched photo's distance (in units
of tau), smoothed. It only asks for the probability to sit on *some* nearby photo (any direction, any session), not on
all of them, so the eight views of a station need not look alike, unlike classifying stations or grid cells.

The comparison Jiahao's guide suggests in its step 3 (--loss cls / soft): classify grid cells of --cell metres.
The classes are the cells that hold training photos, and a class's coordinate is the mean position of its training
photos. The classifier is a cosine classifier on the same descriptor, p_c = softmax_c(beta * cos(f_i, w_c)), with w_c
starting as the class's mean clean descriptor (so before training it is a nearest-class-mean classifier) and learnt at
--head-lr times the backbone's learning rate. cls: cross-entropy with the photo's own cell. soft: cross-entropy with
labels spread over the cells by distance, q_c proportional to exp(-(metres from photo i to class c) / tau). Both
evaluate twice: as retrieval with the fine-tuned backbone (the "val" numbers, comparable with soft NCA) and as a
classifier (top 5 classes, their coordinates averaged with the same softmax(100 * cosine) weights; and top 1).

--model megaloc-nolin (or boq, megaloc; see vpr.py) fine-tunes a place-recognition model the same way instead of
the DINOv2 release: its descriptor replaces the class + mean-patch one, the last --train-blocks blocks, the final norm
and the aggregation head are trained, and backbone.pth then holds the whole model's state_dict (backbone.* and head.*),
which build_vpr_submission.py --weights and build_vpr_views.py --tuned take. With --train-blocks 0 only the aggregation
head and the final norm are trained and the transformer blocks stay frozen (the final model). Use --hw 224x224 (the
project's required input size) and the retrieval beta that suits the descriptor (--beta 30 --beta-eval 30 for MegaLoc).

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python train.py --split fold0 --name d224_fold0 --hw 224x224 --tau 25 --save
      DINOv2, its last 4 blocks: train on that split's gallery, evaluate on its queries
  python train.py --split fold0 --name mlhead_fold0 --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 0 --save
      MegaLoc, its aggregation head only
  python train.py --split all --name mlhead_all --model megaloc-nolin --hw 224x224 --beta 30 --beta-eval 30 --tau 25 --train-blocks 0 --save
      every photo, for the submission (nothing to evaluate)
  python train.py --split fold0 --name cls_fold0 --loss cls
      classify 15 m cells instead
Splits are common.py's: fold0..fold4, no_cloudy, no_sunny, no_1121, plus "all".
Writes ft_runs/<name>/result.json (settings, curve, final errors), feats.pt (final descriptors of all 1696 photos) and,
with --save, backbone.pth (same key names as the official DINOv2 checkpoint) and, for cls / soft, head.pth (class weights
and coordinates).
"""
import argparse
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.transforms import functional as TF

from common import HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy

INPUT_HW = (224, 224)  # the input size the project requires
SOURCE_HW = (384, 288)  # augmentation source: photos shrunk to 3:4; a crop of 50% of the area is still 272 x 204
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
ARCHS = {"vitb14": dict(embed_dim=768, depth=12, num_heads=12), "vits14": dict(embed_dim=384, depth=12, num_heads=6)}
RUNS = HERE / "ft_runs"
TOP_K, BETA_EVAL = 5, 100.0  # the submission's prediction rule


def import_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


tpl = import_from(HERE / "submission_template" / "model.py", "tpl_model")  # the ViT the submission runs


def load_backbone(arch):
    net = tpl.DinoViT(**ARCHS[arch])
    ckpt = Path(torch.hub.get_dir()) / "checkpoints" / f"dinov2_{arch}_pretrain.pth"
    sd = torch.load(ckpt, map_location="cpu") if ckpt.exists() else \
        torch.hub.load("facebookresearch/dinov2", f"dinov2_{arch}").state_dict()
    net.load_state_dict(sd, strict=True)
    return net


def embed(net, x):
    cls, mean = net(x)
    return F.normalize(torch.cat([F.normalize(cls.float(), dim=1), F.normalize(mean.float(), dim=1)], 1), dim=1)


def load_images(rows, device, input_hw=INPUT_HW):
    """-> (augmentation sources [n, 3, 384, 288], clean inputs [n, 3, *input_hw]) as uint8 on the GPU.
    The clean input is PIL's bilinear resize, i.e. exactly what transforms.Resize(input_hw) feeds the submission."""
    src = torch.empty(len(rows), 3, *SOURCE_HW, dtype=torch.uint8, device=device)
    clean = torch.empty(len(rows), 3, *input_hw, dtype=torch.uint8, device=device)
    for i, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for dst, hw in ((clean, input_hw), (src, SOURCE_HW)):
            dst[i] = torch.from_numpy(np.asarray(im.resize(hw[::-1], Image.BILINEAR)).copy()).permute(2, 0, 1)
    return src, clean


def augment(src, mean, std, input_hw=INPUT_HW):
    """One photo [3, H, W] uint8 on the GPU -> normalised [3, *input_hw]. Section 6 of Jiahao's guide: crops that
    keep >= 50% of the area at close to 3:4, colour jitter, sometimes grey or blurred, sometimes a small block erased; no
    flips and no rotations. The 3:4 crop is resized to input_hw like the clean photo is (224 x 224 squashes both alike)."""
    INPUT_HW = input_hw  # noqa: N806  (the code below was written for the module constant)
    H, W = src.shape[-2:]
    h, w = H, W
    for _ in range(10):
        area = H * W * random.uniform(0.5, 1.0)
        ar = 0.75 * math.exp(random.uniform(math.log(0.9), math.log(1.1)))  # width / height
        hh, ww = round(math.sqrt(area / ar)), round(math.sqrt(area * ar))
        if hh <= H and ww <= W:
            h, w = hh, ww
            break
    top, left = random.randint(0, H - h), random.randint(0, W - w)
    x = src[:, top:top + h, left:left + w].float().div(255)
    x = F.interpolate(x[None], size=INPUT_HW, mode="bilinear", antialias=True, align_corners=False)[0].clamp(0, 1)
    x = TF.adjust_brightness(x, random.uniform(0.65, 1.35))
    x = TF.adjust_contrast(x, random.uniform(0.65, 1.35))
    x = TF.adjust_saturation(x, random.uniform(0.65, 1.35))
    x = TF.adjust_hue(x, random.uniform(-0.03, 0.03))
    if random.random() < 0.1:
        x = TF.rgb_to_grayscale(x, num_output_channels=3)
    if random.random() < 0.2:
        s = random.uniform(0.1, 2.0)
        x = TF.gaussian_blur(x, [9, 9], [s, s])
    x = (x - mean) / std
    if random.random() < 0.25:  # a small occluder, like a pedestrian or a car: 2-10% of the image, set to the mean colour
        area = INPUT_HW[0] * INPUT_HW[1] * random.uniform(0.02, 0.1)
        ar = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
        eh, ew = min(int(math.sqrt(area * ar)), INPUT_HW[0]), min(int(math.sqrt(area / ar)), INPUT_HW[1])
        t, l = random.randint(0, INPUT_HW[0] - eh), random.randint(0, INPUT_HW[1] - ew)
        x[:, t:t + eh, l:l + ew] = 0
    return x


def summary(err):
    return {"mean": round(err.mean().item(), 2), "median": round(err.median().item(), 2),
            "within_10m": round((err <= 10).float().mean().item(), 4),
            "over_50m": round((err > 50).float().mean().item(), 4), "n_query": len(err)}


def report(tag, s):
    print(f"{tag}: mean {s['mean']:.2f} m, median {s['median']:.2f} m, <=10 m {100 * s['within_10m']:.0f}%, "
          f">50 m {100 * s['over_50m']:.1f}%", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="fold0")
    p.add_argument("--name", required=True)
    p.add_argument("--arch", choices=ARCHS, default="vitb14")
    p.add_argument("--model", default="dinov2", help="dinov2 (the release, --arch) or a vpr.py model, e.g. megaloc-nolin")
    p.add_argument("--hw", default=f"{INPUT_HW[0]}x{INPUT_HW[1]}", help="input height x width (224x224 is required)")
    p.add_argument("--beta-eval", type=float, default=BETA_EVAL, help="softmax scale of the retrieval rule when evaluating")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--train-blocks", type=int, default=4, help="train the last N transformer blocks (and the final norm)")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--beta", type=float, default=100.0, help="softmax scale on cosine similarity during training")
    p.add_argument("--tau", type=float, default=10.0, help="metres; target weight exp(-distance / tau)")
    p.add_argument("--loss", choices=("nca", "cls", "soft"), default="nca",
                   help="nca: soft NCA over the gallery photos; cls / soft: classify grid cells (hard labels / by distance)")
    p.add_argument("--cell", type=float, default=15.0, help="cls / soft: grid cell size in metres")
    p.add_argument("--head-lr", type=float, default=10.0, help="cls / soft: class weights' learning rate as a multiple of --lr")
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", action="store_true", help="also write backbone.pth")
    args = p.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.allow_tf32 = False  # the final descriptors are computed in full fp32, like the CPU inference
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    start = time.time()

    rows = load_rows()
    ll = latlon(rows)
    xy = to_xy(ll)
    if args.split == "all":
        gm, qm = torch.ones(len(rows), dtype=torch.bool), None
    else:
        gm, qm = splits(rows)[args.split]
    tr = gm.nonzero().squeeze(1)  # training photos = this split's gallery
    n = len(tr)
    keys = [(r["session"], r["device"], r["station"]) for r in rows]
    ids = {k: i for i, k in enumerate(sorted(set(keys)))}
    kid = torch.tensor([ids[k] for k in keys])[tr].to(dev)
    same = kid[:, None] == kid[None, :]  # [n, n] same station, same visit: left out of the softmax
    logw = (-torch.cdist(xy[tr], xy[tr]) / args.tau).float().to(dev)  # [n, n] log target weight
    if args.loss in ("cls", "soft"):
        cell_of = [(int(x // args.cell), int(y // args.cell)) for x, y in xy[tr].tolist()]
        cells = sorted(set(cell_of))  # the classes: cells that hold training photos
        idx = {c: k for k, c in enumerate(cells)}
        label = torch.tensor([idx[c] for c in cell_of])
        centroid = torch.stack([xy[tr][label == k].mean(0) for k in range(len(cells))])  # [C, 2] metres, on the CPU
        target = torch.softmax(-torch.cdist(xy[tr], centroid) / args.tau, 1).float().to(dev)  # [n, C] soft labels
        label = label.to(dev)

    input_hw = tuple(int(v) for v in args.hw.split("x"))
    src, clean = load_images(rows, dev, input_hw)
    mean, std = torch.tensor(MEAN, device=dev).view(3, 1, 1), torch.tensor(STD, device=dev).view(3, 1, 1)
    print(f"{args.name}: split {args.split}, {n} training photos, {0 if qm is None else int(qm.sum())} queries, "
          f"photos loaded in {time.time() - start:.0f}s", flush=True)

    if args.model == "dinov2":
        net = load_backbone(args.arch).to(dev)
        vit, describe = net, (lambda x: embed(net, x))
    else:
        import vpr  # imported here: vpr.py itself imports this module
        net = vpr.load_vpr(args.model, dev)
        vit, describe = net.backbone, net
    net.requires_grad_(False)
    trainable = list(vit.blocks[len(vit.blocks) - args.train_blocks:]) + [vit.norm]
    if args.model != "dinov2":
        trainable.append(net.head)  # the aggregation head is trained too
    params = [q for m in trainable for q in m.parameters()]
    for q in params:
        q.requires_grad_(True)
    net.eval()  # no dropout or batch norm in this ViT, so eval mode is the same as train mode

    @torch.no_grad()
    def features(fp32=False):
        out = []
        for i in range(0, len(rows), 64):
            x = (clean[i:i + 64].float().div(255) - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=not fp32):
                out.append(describe(x).float())
        return torch.cat(out)

    def errors(f_all):
        f = F.normalize(f_all.double().cpu(), dim=1)
        pred = to_latlon(predict_xy(f[qm] @ f[gm].T, xy[gm], "mean", TOP_K, args.beta_eval, None))
        return haversine_m(pred, ll[qm])

    def cls_errors(f_all, k=TOP_K):
        """cls / soft used as a classifier: its top k classes' coordinates averaged with softmax(100 * cosine) weights."""
        f = F.normalize(f_all.double().cpu(), dim=1)
        w = F.normalize(head[0].detach().double().cpu(), dim=1)
        pred = to_latlon(predict_xy(f[qm] @ w.T, centroid, "mean", k, BETA_EVAL, None))
        return haversine_m(pred, ll[qm])

    tr_dev = tr.to(dev)
    f_all = features()  # clean descriptors before any update
    head = []
    if args.loss in ("cls", "soft"):  # class weights start as each class's mean clean descriptor
        w0 = torch.zeros(len(cells), f_all.shape[1], device=dev).index_add_(0, label, f_all[tr_dev].float())
        head = [torch.nn.Parameter(F.normalize(w0, dim=1))]
    groups = [{"params": [q for q in params if q.ndim >= 2], "weight_decay": args.wd},
              {"params": [q for q in params if q.ndim < 2], "weight_decay": 0.0}]
    if head:
        groups.append({"params": head, "weight_decay": 0.0, "lr": args.lr * args.head_lr})
    opt = torch.optim.AdamW(groups, lr=args.lr)
    steps = math.ceil(n / args.batch)
    total, warm = steps * args.epochs, steps
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    curve, cls_curve, losses = [], [], []
    for ep in range(args.epochs):
        if ep:
            f_all = features()
        bank = f_all[tr_dev]
        if qm is not None:
            curve.append(round(errors(f_all).mean().item(), 2))
            if head:
                cls_curve.append(round(cls_errors(f_all).mean().item(), 2))
        perm = torch.randperm(n, device=dev)
        total_loss = 0.0
        for s in range(steps):
            b = perm[s * args.batch:(s + 1) * args.batch]
            if args.no_aug:
                x = (clean[tr_dev[b]].float().div(255) - mean) / std
            else:
                x = torch.stack([augment(src[i], mean, std, input_hw) for i in tr_dev[b].tolist()])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = describe(x)
            if args.loss == "nca":
                logits = (args.beta * f @ bank.T).masked_fill(same[b], float("-inf"))
                loss = (torch.logsumexp(logits, 1) - torch.logsumexp(logits + logw[b], 1)).mean()
            else:
                logp = torch.log_softmax(args.beta * f @ F.normalize(head[0], dim=1).T, 1)
                loss = F.nll_loss(logp, label[b]) if args.loss == "cls" else -(target[b] * logp).sum(1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params + head, 1.0)
            opt.step()
            sched.step()
            total_loss += loss.item() * len(b)
        losses.append(round(total_loss / n, 4))
        print(f"epoch {ep + 1:2d}/{args.epochs}  loss {losses[-1]:.4f}" + (f"  val before it {curve[-1]:.2f} m" if curve else "")
              + (f" (classifier {cls_curve[-1]:.2f} m)" if cls_curve else "") + f"  {time.time() - start:.0f}s", flush=True)

    f_all = features(fp32=True)
    out = RUNS / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"files": [r["file_name"] for r in rows], "split": args.split, "feats": f_all.half().cpu()}, out / "feats.pt")
    result = {"args": vars(args), "split": args.split, "n_train": n, "loss": losses, "val_curve_bf16": curve,
              "minutes": round((time.time() - start) / 60, 2)}
    if head:
        result["n_classes"] = len(cells)
        result["val_cls_curve_bf16"] = cls_curve
    if qm is not None:
        err = errors(f_all)
        result["val"] = summary(err)
        result["val_errors_m"] = [round(e, 2) for e in err.tolist()]
        result["val_files"] = [r["file_name"] for r, q in zip(rows, qm.tolist()) if q]
        report("final (fp32)", result["val"])
        if head:
            err = cls_errors(f_all)
            result["val_cls"] = summary(err)
            result["val_cls_top1"] = summary(cls_errors(f_all, 1))
            result["val_cls_errors_m"] = [round(e, 2) for e in err.tolist()]
            report("classifier top 5 (fp32)", result["val_cls"])
            report("classifier top 1 (fp32)", result["val_cls_top1"])
    if args.save:
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, out / "backbone.pth")
        if head:
            torch.save({"weight": F.normalize(head[0].detach(), dim=1).cpu(), "latlon": to_latlon(centroid),
                        "cells": cells, "cell_m": args.cell, "beta": args.beta}, out / "head.pth")
    with open(out / "result.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out} in {result['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
