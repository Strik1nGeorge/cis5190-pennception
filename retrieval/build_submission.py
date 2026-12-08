"""Package the DINOv2 retrieval model for the leaderboard (model.py + preprocess.py + model.pth; README steps 2 and 3).

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python build_submission.py --arch vitb14 --gallery all   --out submissions/dinov2_b_224
  python build_submission.py --arch vitb14 --gallery train --out checks/dinov2_b_224_fold0
  python build_submission.py --arch vitb14 --gallery all   --weights ft_runs/d224_all/backbone.pth   --alpha 0.5 --out submissions/dinov2_b_ft_224
  python build_submission.py --arch vitb14 --gallery train --weights ft_runs/d224_fold0/backbone.pth --alpha 0.5 --out checks/dinov2_b_ft_224_fold0
--hw             input size preprocess.py resizes to, default 224x224 (the size the project requires).
--weights        a backbone fine-tuned by train.py (README step 3) instead of the official DINOv2 release.
--alpha          with --weights: store (1 - alpha) * release + alpha * fine-tuned (WiSE-FT; wise_eval.py compares alphas).
--gallery all    every photo in dataset/ goes into the gallery: the version to submit.
--gallery train  only dataset/train: run the official evaluator on dataset/val with it and the number should match
                 wise_eval.py's fold 0 (a = 0 without --weights, a = --alpha with it; this checks the packaged code and
                 weights, not the method).
model.pth holds the DINOv2 weights (rounded to fp16 to halve the file, unless --fp32) plus the descriptor and
coordinates of every gallery photo. The gallery is computed with the packaged code and the exact weights it ships with.
"""
import argparse
import importlib.util
import re
import shutil
import sys

import torch

from common import HERE, load_rows

ARCHS = {"vitb14": (768, 12, 12, "ViT-B/14"), "vits14": (384, 12, 6, "ViT-S/14")}


def import_from(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", choices=ARCHS, default="vitb14")
    p.add_argument("--gallery", choices=("all", "train"), default="all")
    p.add_argument("--out", required=True)
    p.add_argument("--fp32", action="store_true")
    p.add_argument("--weights", default=None, help="fine-tuned backbone state_dict (train.py --save)")
    p.add_argument("--alpha", type=float, default=1.0, help="with --weights: weight of the fine-tuned backbone")
    p.add_argument("--hw", default="224x224",
                   help="input height x width preprocess.py resizes to; the project requires 224x224")
    args = p.parse_args()
    h, w = (int(v) for v in args.hw.split("x"))
    assert h % 14 == 0 and w % 14 == 0, "both sides must be multiples of the 14-pixel patch"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_rows()
    if args.gallery == "train":
        rows = [r for r in rows if r["split"] == "train"]
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)

    # model.py with this build's constants; preprocess.py as is (newline="" keeps the line endings)
    dim, depth, heads, label = ARCHS[args.arch]
    with open(HERE / "submission_template" / "model.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src, n1 = re.subn(r"^ARCH = dict\(.*$", f"ARCH = dict(embed_dim={dim}, depth={depth}, num_heads={heads})  # {label}", src, flags=re.M)
    src, n2 = re.subn(r"^GALLERY_SIZE = \d+", f"GALLERY_SIZE = {len(rows)}", src, flags=re.M)
    src, n3 = re.subn(r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})", src, flags=re.M)
    assert n1 == n2 == n3 == 1
    with open(out / "model.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    with open(HERE / "submission_template" / "preprocess.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src, n4 = re.subn(r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})", src, flags=re.M)
    assert n4 == 1
    with open(out / "preprocess.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    pkg = import_from(out / "model.py", "pkg_model")
    pre = import_from(out / "preprocess.py", "pkg_preprocess")
    tf = pre.get_inference_transform()
    assert tf(pre.load_image(rows[0]["path"])).shape[-2:] == (h, w), "preprocess.py must give the input size"

    # weights: the official DINOv2 release (or our fine-tuned copy of it), rounded the way they will be stored
    hub = torch.hub.load("facebookresearch/dinov2", f"dinov2_{args.arch}")
    base = hub.state_dict()
    if args.weights:
        tuned = torch.load(args.weights, map_location="cpu")
        assert tuned.keys() == base.keys()
        base = {k: (1 - args.alpha) * base[k].float() + args.alpha * tuned[k].float() for k in base}
        print(f"backbone: {args.weights}, alpha {args.alpha:g}")
    sd = {k: (v.float() if args.fp32 else v.half().float()) for k, v in base.items()}
    hub.load_state_dict(sd)
    net = pkg.RetrievalNet()
    net.backbone.load_state_dict(sd, strict=True)
    net.to(device).eval()
    hub.to(device).eval()

    with torch.no_grad():
        # the copied ViT must reproduce the official implementation
        x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[:16]]).to(device)
        cls, mean = net.backbone(x)
        ref = hub.forward_features(x)
        diff = max((cls - ref["x_norm_clstoken"]).abs().max().item(), (mean - ref["x_norm_patchtokens"].mean(1)).abs().max().item())
        print(f"max difference from the official DINOv2 code: {diff:.2e}")
        assert diff < 1e-3, "the copied ViT does not match the official one"

        feats = []
        for i in range(0, len(rows), 32):
            x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[i:i + 32]]).to(device)
            feats.append(net.embed(x).cpu())
    net.cpu()
    net.gallery_feats.copy_(torch.cat(feats))
    net.gallery_latlon.copy_(torch.tensor([[r["lat"], r["lon"]] for r in rows], dtype=torch.float64))

    state = net.state_dict()
    if not args.fp32:
        state = {k: (v.half() if k.startswith("backbone.") else v) for k, v in state.items()}
    torch.save(state, out / "model.pth")
    size = (out / "model.pth").stat().st_size / 2 ** 20
    print(f"wrote {out}: {label}, input {h}x{w}, gallery {len(rows)} photos ({args.gallery}), model.pth {size:.1f} MB")


if __name__ == "__main__":
    main()
