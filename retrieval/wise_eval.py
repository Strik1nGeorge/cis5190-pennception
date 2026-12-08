"""Weight-space ensembles of a fine-tuned backbone with its published weights (WiSE-FT, Wortsman et al. 2022):
    weights = (1 - a) * released + a * fine-tuned
a = 0 is the published model (no fine-tuning), a = 1 is the fine-tuned run itself. Each split is evaluated with the run that was
trained on that split's gallery (train.py --save), with the submission's prediction rule, descriptors in fp32.

Usage (inside CIS5190_519_Dataset/retrieval), for DINOv2 (README steps 2 and 3):
  python wise_eval.py d224 --hw 224x224 --alphas 0 0.5 1
For a fine-tuned place-recognition model (--model, as in train.py), "released" is that model's published weights.
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import FOLDS, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from train import ARCHS, BETA_EVAL, INPUT_HW, MEAN, RUNS, STD, TOP_K, embed, load_backbone

SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prefix")
    p.add_argument("--alphas", type=float, nargs="+", default=[0.0, 0.5, 0.75, 1.0])
    p.add_argument("--arch", choices=ARCHS, default="vitb14")
    p.add_argument("--model", default="dinov2", help="dinov2 (the release, --arch) or a vpr.py model, e.g. megaloc-nolin")
    p.add_argument("--hw", default=f"{INPUT_HW[0]}x{INPUT_HW[1]}", help="input height x width")
    p.add_argument("--beta", type=float, default=BETA_EVAL, help="softmax scale of the retrieval rule")
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    hw = tuple(int(v) for v in args.hw.split("x"))

    rows = load_rows()
    ll = latlon(rows)
    xy = to_xy(ll)
    masks = splits(rows)
    clean = torch.stack([torch.from_numpy(np.asarray(Image.open(r["path"]).convert("RGB").resize(hw[::-1], Image.BILINEAR)).copy())
                         .permute(2, 0, 1) for r in rows]).to(dev)
    mean, std = torch.tensor(MEAN, device=dev).view(3, 1, 1), torch.tensor(STD, device=dev).view(3, 1, 1)
    if args.model == "dinov2":
        net = load_backbone(args.arch).to(dev).eval()
        describe = lambda x: embed(net, x)  # noqa: E731
    else:
        import vpr
        net = vpr.load_vpr(args.model, dev).eval()
        describe = net
    released = {k: v.clone() for k, v in net.state_dict().items()}

    table = {}
    for split in SPLITS:
        path = RUNS / f"{args.prefix}_{split}" / "backbone.pth"
        if not path.exists():
            continue
        tuned = torch.load(path, map_location=dev)
        gm, qm = masks[split]
        for a in args.alphas:
            net.load_state_dict({k: (1 - a) * released[k] + a * tuned[k] for k in released})
            with torch.no_grad():
                f = torch.cat([describe((clean[i:i + 64].float().div(255) - mean) / std).float() for i in range(0, len(rows), 64)])
            f = F.normalize(f.double().cpu(), dim=1)
            err = haversine_m(to_latlon(predict_xy(f[qm] @ f[gm].T, xy[gm], "mean", TOP_K, args.beta, None)), ll[qm])
            table[split, a] = (err.mean().item(), (err > 50).float().mean().item())
            print(f"{split:10s} a={a:<5g} mean {err.mean().item():6.2f} m  median {err.median().item():6.2f} m  "
                  f">50 m {100 * (err > 50).float().mean().item():4.1f}%", flush=True)

    print(f"\n{'a':>6s}" + "".join(f"{s:>10s}" for s in SPLITS) + f"{'5-fold':>9s}{'c+s':>8s}")
    for a in args.alphas:
        v = {s: table[s, a][0] for s in SPLITS if (s, a) in table}
        line = f"{a:6g}" + "".join(f"{v[s]:10.2f}" if s in v else f"{'-':>10s}" for s in SPLITS)
        if all(s in v for s in FOLDS):
            line += f"{sum(v[s] for s in FOLDS) / 5:9.2f}"
        if "no_cloudy" in v and "no_sunny" in v:
            line += f"{(v['no_cloudy'] + v['no_sunny']) / 2:8.2f}"
        print(line)


if __name__ == "__main__":
    main()
