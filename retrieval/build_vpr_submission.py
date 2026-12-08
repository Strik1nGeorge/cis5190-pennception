"""Package a place-recognition retrieval model (vpr.py) for the leaderboard: model.py + preprocess.py + model.pth.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python build_vpr_submission.py --kind megaloc-nolin --hw 224x224 --gallery all   --out submissions/megaloc_224
  python build_vpr_submission.py --kind megaloc-nolin --hw 224x224 --gallery train --out checks/megaloc_224_fold0
--kind      megaloc, megaloc-nolin (MegaLoc without its last linear layer: same accuracy here, half the file), boq
--hw        input height x width that preprocess.py resizes to. The project requires 224x224 (project PDF section 2.3.1
            and FAQ).
--net-hw    optional: upsample the input to this size inside the network (not used for any package we report).
            Bilinear upsampling adds no detail; the model still only sees a 224 x 224 image.
--beta      softmax scale for averaging the top 5 matches (30 was best on the validation splits in vpr.py)
--gallery   all: every photo in dataset/ (the version to submit); train: only dataset/train, so the official evaluator on
            dataset/val must reproduce vpr.py's fold 0 (this checks the packaged code and weights, not the method)
--weights   a fine-tuned state_dict of the same model, stored as (1 - alpha) * published + alpha * fine-tuned (--alpha)
model.pth holds the network weights rounded to fp16, fp16 descriptors and the coordinates of every gallery photo. The
gallery is computed with the packaged code and the exact rounded weights it ships with, and the packaged code is
checked against vpr.py on 16 photos. The state_dict keys (backbone.*, head.*, gallery_*) are the ones the official
evaluator loads into Model.model: it silently skips keys that do not match, so they must stay this way.
"""
import argparse
import re

import torch
import torch.nn.functional as F

import vpr
from common import HERE, load_rows
from train import import_from


def fill(src, pattern, value):
    src, n = re.subn(pattern, value, src, count=1, flags=re.M)
    assert n == 1, pattern
    return src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="megaloc-nolin")
    p.add_argument("--hw", default="224x224")
    p.add_argument("--net-hw", default=None)
    p.add_argument("--beta", type=float, default=30.0)
    p.add_argument("--gallery", choices=("all", "train"), default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--weights", default=None)
    p.add_argument("--alpha", type=float, default=1.0)
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = (int(v) for v in args.hw.split("x"))
    net_hw = tuple(int(v) for v in args.net_hw.split("x")) if args.net_hw else None
    to_net = (lambda x: F.interpolate(x, size=net_hw, mode="bilinear", align_corners=False)) if net_hw else (lambda x: x)

    rows = load_rows()
    if args.gallery == "train":
        rows = [r for r in rows if r["split"] == "train"]
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)

    # weights: the published model (or our fine-tuned copy mixed with it), rounded the way they will be stored
    ref = vpr.load_vpr(args.kind, device).eval()
    sd = ref.state_dict()
    if args.weights:
        tuned = torch.load(args.weights, map_location=device, weights_only=True)
        assert tuned.keys() == sd.keys()
        sd = {k: (1 - args.alpha) * sd[k].float() + args.alpha * tuned[k].float() for k in sd}
        print(f"weights: {args.weights}, alpha {args.alpha:g}")
    sd = {k: v.half().float() for k, v in sd.items()}
    ref.load_state_dict(sd)
    with torch.no_grad():
        dim = ref(to_net(torch.zeros(1, 3, h, w, device=device))).shape[1]

    # model.py and preprocess.py with this build's constants (newline="" keeps the line endings)
    with open(HERE / "submission_template" / "model_vpr.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src = fill(src, r'^KIND = "[^"]*"', f'KIND = "{args.kind}"')
    src = fill(src, r"^GALLERY_SIZE = \d+", f"GALLERY_SIZE = {len(rows)}")
    src = fill(src, r"^DIM = \d+", f"DIM = {dim}")
    src = fill(src, r"^TOP_K, BETA = 5, [\d.]+", f"TOP_K, BETA = 5, {args.beta:g}")
    src = fill(src, r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})")
    src = fill(src, r"^NET_HW = None", f"NET_HW = {net_hw}")
    with open(out / "model.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    with open(HERE / "submission_template" / "preprocess.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src = fill(src, r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})")
    with open(out / "preprocess.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    pkg = import_from(out / "model.py", "pkg_vpr_model")
    pre = import_from(out / "preprocess.py", "pkg_vpr_preprocess")
    tf = pre.get_inference_transform()

    net = pkg.RetrievalNet()
    net.load_state_dict({**sd, "gallery_feats": net.gallery_feats, "gallery_latlon": net.gallery_latlon}, strict=True)
    net.to(device).eval()
    with torch.no_grad():
        x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[:16]]).to(device)
        assert x.shape[-2:] == (h, w), "preprocess.py must give the input size"
        diff = (net.embed(x) - ref(to_net(x))).abs().max().item()
        print(f"max difference from vpr.py: {diff:.2e}")
        assert diff < 1e-4, "the packaged model does not match vpr.py"
        feats = []
        for i in range(0, len(rows), 32):
            x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[i:i + 32]]).to(device)
            feats.append(net.embed(x).cpu())
    net.cpu()
    net.gallery_feats.copy_(torch.cat(feats).half())
    net.gallery_latlon.copy_(torch.tensor([[r["lat"], r["lon"]] for r in rows], dtype=torch.float64))

    state = {k: (v.half() if k.startswith(("backbone.", "head.")) else v) for k, v in net.state_dict().items()}
    torch.save(state, out / "model.pth")
    size = (out / "model.pth").stat().st_size / 2 ** 20
    print(f"wrote {out}: {args.kind}, input {h}x{w}" + (f" upsampled to {net_hw[0]}x{net_hw[1]}" if net_hw else "")
          + f", beta {args.beta:g}, {dim}-d, gallery {len(rows)} photos ({args.gallery}), model.pth {size:.1f} MB")


if __name__ == "__main__":
    main()
