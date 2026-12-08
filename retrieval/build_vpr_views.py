"""Package place-recognition retrieval (vpr.py) with extra stored versions of every gallery photo for the leaderboard:
one model.py, preprocess.py, model.pth. The default is MegaLoc + BoQ; the final model megaloc_head_224_crops4 is MegaLoc
alone (--kinds megaloc-nolin) with its aggregation head trained on our photos (--tuned ... --alpha 1).

Every gallery photo is stored as itself plus fixed crops of it (gallery_aug.py; by default zoomed in 1.25x and 1.5x, and
zoomed in 1.25x turned a little left / right). Each crop is cut from the stored photo (448 x 597) and resized to
224 x 224 like the plain photo, so nothing is upsampled; the test photos are used exactly as preprocess.py gives them.
A gallery photo's similarity is the best over its versions of the cosine similarity (with two sub-models, of the average
of the two cosine similarities), then the top 5 are averaged with softmax(beta * similarity) weights, as gallery_aug.py
evaluates it.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python build_vpr_views.py --kinds megaloc-nolin --tuned megaloc-nolin=ft_runs/mlhead_all/backbone.pth --alpha 1 \
      --gallery all   --out submissions/megaloc_head_224_crops4
  python build_vpr_views.py --kinds megaloc-nolin --tuned megaloc-nolin=ft_runs/mlhead_fold0/backbone.pth --alpha 1 \
      --gallery train --out checks/megaloc_head_224_crops4_fold0
  python build_vpr_views.py --tuned megaloc-nolin=ft_runs/mlhead_all/backbone.pth --alpha 1 \
      --gallery all   --out submissions/megaloc_head_boq_224_crops4
--kinds    the sub-models, whose cosine similarities are averaged (default megaloc-nolin boq)
--views    the crops stored besides the photo itself, names from gallery_aug.VIEWS (default c80 c65 l80 r80; the
           6-crop variant adds l50 r50)
--gallery  all: every photo in dataset/ (the version to submit); train: only dataset/train, so the official evaluator on
           dataset/val must reproduce the fold-0 error of the local validation (final_predictions.py for the final
           model), which checks the packaged code and weights
--tuned    KIND=PATH: that sub-model gets (1 - alpha) * published + alpha * fine-tuned weights (alpha 1 is the
           fine-tuned run itself), PATH being a train.py --save state_dict. Use the run trained on the same photos as the
           gallery: <prefix>_all for --gallery all, <prefix>_fold0 (dataset/train only) for --gallery train.
           partner_eval.py evaluates the head-trained MegaLoc with BoQ.
model.pth holds every sub-model's weights rounded to fp16 (keys nets.<i>.backbone.* and nets.<i>.head.*), each
sub-model's gallery descriptors as int8 [versions, photos, dim] (gallery_feats<i>; each descriptor scaled so its largest
entry is 127, as gallery_aug.py --int8) with the inverse norm of every stored vector (gallery_inv_norm<i>), and the
gallery coordinates. The official evaluator silently skips state_dict keys that do not match Model.model, so the key
names must stay as they are.
"""
import argparse

import torch
from PIL import Image

import vpr
from build_vpr_submission import fill
from common import HERE, load_rows
from train import import_from
from gallery_aug import VIEWS as VIEW_SPECS
from gallery_aug import make_view


def crop(im, box):
    """The same crop as gallery_aug.make_view: box = (left, top, right, bottom) as fractions, rounded to pixels."""
    left, top, right, bottom = box
    return im.crop((round(left * im.width), round(top * im.height), round(right * im.width), round(bottom * im.height)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kinds", nargs="+", default=["megaloc-nolin", "boq"])
    p.add_argument("--views", nargs="+", default=["c80", "c65", "l80", "r80"])
    p.add_argument("--hw", default="224x224")
    p.add_argument("--beta", type=float, default=30.0)
    p.add_argument("--gallery", choices=("all", "train"), default="all")
    p.add_argument("--tuned", nargs="*", default=[], help="KIND=PATH: mix that sub-model with a fine-tuned state_dict")
    p.add_argument("--alpha", type=float, default=0.25, help="weight of the fine-tuned state_dict in the mix")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    tuned = dict(t.split("=", 1) for t in args.tuned)
    assert set(tuned) <= set(args.kinds), "--tuned names a kind that is not packaged"
    assert all("box" in VIEW_SPECS[v] and "rot" not in VIEW_SPECS[v] for v in args.views), "only plain crops are supported"
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, w = (int(v) for v in args.hw.split("x"))
    assert (h, w) == (224, 224), "gallery_aug.make_view resizes to 224 x 224"
    names = ["photo"] + list(args.views)

    rows = load_rows()
    if args.gallery == "train":
        rows = [r for r in rows if r["split"] == "train"]
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)

    # reference models (vpr.py) with their weights rounded the way they will be stored
    refs, sds, dims = [], [], []
    for kind in args.kinds:
        ref = vpr.load_vpr(kind, device).eval()
        if kind in tuned:  # WiSE-FT: published weights averaged with the run fine-tuned on our photos
            released = ref.state_dict()
            ft = torch.load(HERE / tuned[kind], map_location=device, weights_only=True)
            assert set(ft) == set(released), f"{tuned[kind]} does not match {kind}'s keys"
            ref.load_state_dict({k: (1 - args.alpha) * released[k] + args.alpha * ft[k] for k in released})
            print(f"{kind}: weights = {1 - args.alpha:g} * published + {args.alpha:g} * {tuned[kind]}")
        sd = {k: v.half().float() for k, v in ref.state_dict().items()}
        ref.load_state_dict(sd)
        with torch.no_grad():
            dims.append(ref(torch.zeros(1, 3, h, w, device=device)).shape[1])
        refs.append(ref)
        sds.append(sd)

    # model.py and preprocess.py with this build's constants (newline="" keeps the line endings)
    with open(HERE / "submission_template" / "model_vpr_views.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src = fill(src, r"^KINDS = \[[^\]]*\]", f"KINDS = {list(args.kinds)!r}")
    src = fill(src, r"^DIMS = \[[^\]]*\]", f"DIMS = {dims!r}")
    src = fill(src, r"^GALLERY_SIZE = \d+", f"GALLERY_SIZE = {len(rows)}")
    src = fill(src, r"^VIEWS = \[[^\]]*\]", f"VIEWS = {names!r}")
    src = fill(src, r"^TOP_K, BETA = 5, [\d.]+", f"TOP_K, BETA = 5, {args.beta:g}")
    src = fill(src, r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})")
    with open(out / "model.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    with open(HERE / "submission_template" / "preprocess.py", encoding="utf-8", newline="") as f:
        src = f.read()
    src = fill(src, r"^INPUT_HW = \(\d+, \d+\)", f"INPUT_HW = ({h}, {w})")
    with open(out / "preprocess.py", "w", encoding="utf-8", newline="") as f:
        f.write(src)
    pkg = import_from(out / "model.py", "pkg_vpr_views_model")
    pre = import_from(out / "preprocess.py", "pkg_vpr_views_preprocess")
    tf = pre.get_inference_transform()
    mean = torch.tensor(pre.IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(pre.IMAGE_STD).view(3, 1, 1)

    def versions(path):
        """The photo and its crops, each resized to 224 x 224 and normalised the way preprocess.py does it."""
        im = pre.load_image(path)
        return [tf(im)] + [tf(crop(im, VIEW_SPECS[v]["box"])) for v in args.views]

    net = pkg.RetrievalNet().to(device)
    for i, sd in enumerate(sds):
        net.nets[i].load_state_dict(sd, strict=True)
    net.eval()
    with torch.no_grad():
        x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[:16]]).to(device)
        assert x.shape[-2:] == (h, w), "preprocess.py must give the input size"
        for i, ref in enumerate(refs):
            diff = (net.nets[i](x) - ref(x)).abs().max().item()
            print(f"{args.kinds[i]}: max difference from vpr.py {diff:.2e}")
            assert diff < 1e-4, "a packaged sub-model does not match vpr.py"
        diff = 0.0
        for r in rows[:16]:  # the crops must be the ones gallery_aug.py evaluated
            raw = Image.open(r["path"]).convert("RGB")
            for v, mine in zip(args.views, versions(r["path"])[1:]):
                ref_view = (make_view(raw, VIEW_SPECS[v]).float() / 255 - mean) / std
                diff = max(diff, (mine - ref_view).abs().max().item())
        print(f"crops: max difference from gallery_aug.make_view {diff:.2e}")
        assert diff < 1e-5, "the packaged crops differ from the evaluated ones"

        feats = [[[] for _ in names] for _ in refs]  # [sub-model][version] -> batches of descriptors
        for j in range(0, len(rows), 32):
            batch = [versions(r["path"]) for r in rows[j:j + 32]]
            for k in range(len(names)):
                x = torch.stack([b[k] for b in batch]).to(device)
                for i, sub in enumerate(net.nets):
                    feats[i][k].append(sub(x))
        feats = [torch.stack([torch.cat(fk) for fk in fi]) for fi in feats]  # [versions, photos, dim], L2-normalised
        for i, f in enumerate(feats):
            scale = f.abs().amax(2, keepdim=True) / 127
            q = (f / scale).round().clamp(-127, 127)
            getattr(net, f"gallery_feats{i}").copy_(q.to(torch.int8))
            getattr(net, f"gallery_inv_norm{i}").copy_(1 / q.norm(dim=2))
        net.gallery_latlon.copy_(torch.tensor([[r["lat"], r["lon"]] for r in rows], dtype=torch.float64))

        # the stored int8 gallery against the float descriptors, for 16 photos as queries
        x = torch.stack([tf(pre.load_image(r["path"])) for r in rows[:16]]).to(device)
        qs = [sub(x) for sub in net.nets]
        exact = torch.stack([sum(q @ f[k].T for q, f in zip(qs, feats)) / len(qs) for k in range(len(names))]).amax(0)
        diff = (net.similarities(x) - exact).abs().max().item()
        print(f"int8 gallery: max similarity difference from float {diff:.2e}")
        assert diff < 5e-3, "the int8 gallery does not reproduce the float similarities"
    del refs, feats

    state = {k: (v.half() if k.startswith("nets.") else v).cpu() for k, v in net.state_dict().items()}
    torch.save(state, out / "model.pth")
    size = (out / "model.pth").stat().st_size / 2 ** 20
    mix = "".join(f", {k} mixed {args.alpha:g} with {v}" for k, v in tuned.items())
    print(f"wrote {out}: {' + '.join(args.kinds)}, input {h}x{w}, beta {args.beta:g}, dims {dims}, versions {names}, "
          f"gallery {len(rows)} photos ({args.gallery}){mix}, model.pth {size:.1f} MB")


if __name__ == "__main__":
    main()
