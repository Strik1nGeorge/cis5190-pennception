"""Place-recognition models as drop-in descriptors for the retrieval submission.

Two published DINOv2-B models trained for visual place recognition (same place, different season / year / viewpoint):
  megaloc  MegaLoc (Berton & Masone, CVPRW 2025; github.com/gmberton/MegaLoc, MIT)       vpr_weights/megaloc/model.safetensors
  boq      BoQ, DINOv2 version (Ali-bey et al., CVPR 2024; github.com/amaralibey/Bag-of-Queries, MIT)
                                                                                          vpr_weights/boq/dinov2_12288.pth

The aggregation heads are re-implemented here from the authors' code (read, not run). MegaLoc uses the SALAD head
(Izquierdo & Civera, CVPR 2024; github.com/serizba/salad): an optimal-transport (Sinkhorn) assignment of the patch
features to 64 clusters plus a global token, followed by a linear layer 16640 -> 8448. BoQ feeds the patch features (before DINOv2's final LayerNorm) through two blocks of learnt
queries with cross-attention. The backbone is the DinoViT copy in submission_template/model.py. Weights are read as plain tensors
(a safetensors parser below, torch.load(weights_only=True)), so no code from the downloads runs.

Retrieval is the submission's rule: the top 5 gallery photos averaged with softmax(beta * cosine) weights; --betas
tries several betas (picked on the validation splits, so the best number is slightly optimistic).

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):
  python vpr.py --models megaloc-nolin boq --sizes 224x224 --betas 20 30 50 --save-feats
"""
import argparse
import csv
import json
import math
import struct
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from common import FOLDS, HERE, haversine_m, latlon, load_rows, splits, to_latlon, to_xy
from evaluate import predict_xy
from train import import_from

tpl = import_from(HERE / "submission_template" / "model.py", "tpl_model")
pre = import_from(HERE / "submission_template" / "preprocess.py", "tpl_pre")
WEIGHTS = HERE / "vpr_weights"
SAMPLES = HERE.parents[1] / "ProjectA" / "train"  # the 10 official sample photos (metadata.csv + IMG_*.jpg)
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
SPLITS = list(FOLDS) + ["no_cloudy", "no_sunny"]
TOP_K = 5


def read_safetensors(path, device):
    """safetensors file -> {name: tensor on device}. The format: 8-byte little-endian header length, a JSON header giving
    each tensor's dtype, shape and byte range, then the raw data. Tensors go to the device one at a time (RAM is tight)."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    raw = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    dtypes = {"F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16}
    out = {}
    for name, info in header.items():
        if name != "__metadata__":
            a, b = info["data_offsets"]
            out[name] = torch.frombuffer(bytearray(raw[a:b]), dtype=dtypes[info["dtype"]]).reshape(info["shape"]).to(device)
    return out


def matching_probs(scores, dust_bin, iters=3):
    """SALAD's soft assignment of n patch features to m clusters: three Sinkhorn iterations on [B, m, n] scores with an
    extra dustbin row (score dust_bin) that absorbs uninformative patches -> [B, m, n] probabilities (dustbin dropped)."""
    b, m, n = scores.shape
    s = torch.cat([scores, dust_bin.to(scores.dtype).expand(b, 1, n)], 1)
    norm = -math.log(n + m)
    log_a = torch.full((b, m + 1), norm, dtype=s.dtype, device=s.device)
    log_a[:, -1] += math.log(n - m)
    log_b = torch.full((b, n), norm, dtype=s.dtype, device=s.device)
    u, v = torch.zeros_like(log_a), torch.zeros_like(log_b)
    for _ in range(iters):
        u = log_a - torch.logsumexp(s + v.unsqueeze(1), 2)
        v = log_b - torch.logsumexp(s + u.unsqueeze(2), 1)
    return torch.exp(s + u.unsqueeze(2) + v.unsqueeze(1) - norm)[:, :-1]


class SaladHead(nn.Module):
    """SALAD aggregation (salad/models/aggregators/salad.py; MegaLoc's FeatureAggregator + Aggregator)."""

    def __init__(self, dim=768, clusters=64, cluster_dim=128, token_dim=256, mlp=512, out_dim=None):
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(dim, mlp), nn.ReLU(), nn.Linear(mlp, token_dim))
        # index 1 was a dropout layer in training; Identity keeps the checkpoint's key names
        self.cluster_features = nn.Sequential(nn.Conv2d(dim, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, cluster_dim, 1))
        self.score = nn.Sequential(nn.Conv2d(dim, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, clusters, 1))
        self.dust_bin = nn.Parameter(torch.tensor(1.0))
        self.linear = nn.Linear(clusters * cluster_dim + token_dim, out_dim) if out_dim else None

    def forward(self, f, t):  # f [B, C, h, w] patch features, t [B, C] class token
        x = self.cluster_features(f).flatten(2)  # [B, d, n]
        p = matching_probs(self.score(f).flatten(2), self.dust_bin)  # [B, m, n]
        g = F.normalize(self.token_features(t), dim=-1)
        v = F.normalize(torch.einsum("bdn,bmn->bdm", x, p), dim=1).flatten(1)
        out = F.normalize(torch.cat([g, v], -1), dim=-1)
        return out if self.linear is None else F.normalize(self.linear(out), dim=-1)


class BoQBlock(nn.Module):
    def __init__(self, dim, queries, heads):
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=4 * dim, batch_first=True, dropout=0.0)
        self.queries = nn.Parameter(torch.zeros(1, queries, dim))
        self.self_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.encoder(x)
        q = self.queries.expand(len(x), -1, -1)
        q = self.norm_q(q + self.self_attn(q, q, q, need_weights=False)[0])
        return x, self.norm_out(self.cross_attn(q, x, x, need_weights=False)[0])


class BoQHead(nn.Module):
    """Bag-of-Queries aggregation (Bag-of-Queries/src/boq.py), DINOv2 settings from its hubconf.py."""

    def __init__(self, dim=768, proj=384, queries=64, layers=2, row_dim=32):
        super().__init__()
        self.proj_c = nn.Conv2d(dim, proj, kernel_size=3, padding=1)
        self.norm_input = nn.LayerNorm(proj)
        self.boqs = nn.ModuleList([BoQBlock(proj, queries, proj // 64) for _ in range(layers)])
        self.fc = nn.Linear(layers * queries, row_dim)

    def forward(self, f, t=None):
        x = self.norm_input(self.proj_c(f).flatten(2).transpose(1, 2))
        outs = []
        for blk in self.boqs:
            x, out = blk(x)
            outs.append(out)
        return F.normalize(self.fc(torch.cat(outs, 1).transpose(1, 2)).flatten(1), dim=-1)


HEADS = {"megaloc": lambda: SaladHead(cluster_dim=256, out_dim=8448), "boq": BoQHead}


class VPRNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.backbone = tpl.DinoViT(embed_dim=768, depth=12, num_heads=12)
        self.head = HEADS[kind]()
        self.final_norm = kind != "boq"  # BoQ reads the last block's tokens before DINOv2's final LayerNorm

    def forward(self, x):
        vit = self.backbone
        t = vit.patch_embed(x)
        t = torch.cat([vit.cls_token.expand(len(t), -1, -1), t], 1) + vit.pos_encoding(*x.shape[-2:]).to(t.dtype)
        for blk in vit.blocks:
            t = blk(t)
        if self.final_norm:
            t = vit.norm(t)
        h, w = x.shape[-2] // 14, x.shape[-1] // 14
        f = t[:, 1:].transpose(1, 2).reshape(len(t), -1, h, w)
        with torch.autocast(device_type=x.device.type, enabled=False):  # the head (Sinkhorn) always runs in fp32
            return self.head(f.float(), t[:, 0].float())


def low_rank(linear, rank):
    """Replace a Linear by its best rank-r approximation (two Linears, from the SVD of the weight)."""
    w = linear.weight.detach().float()
    u, s, vh = torch.linalg.svd(w, full_matrices=False)
    print(f"low rank {rank}: keeps {100 * (s[:rank] ** 2).sum().item() / (s ** 2).sum().item():.1f}% of the weight's energy")
    a = nn.Linear(w.shape[1], rank, bias=False, device=w.device)
    b = nn.Linear(rank, w.shape[0], device=w.device)
    with torch.no_grad():
        a.weight.copy_(s[:rank, None] * vh[:rank])
        b.weight.copy_(u[:, :rank])
        b.bias.copy_(linear.bias)
    return nn.Sequential(a, b)


def load_vpr(kind, device="cpu"):
    """kind: megaloc or boq; megaloc-nolin drops MegaLoc's last linear layer (16640-d descriptor), megaloc-r<k>
    replaces it by a rank-k approximation (both only to shrink the package)."""
    kind, _, variant = kind.partition("-")
    with torch.device(device):  # build the parameters straight on the device
        net = VPRNet(kind)
    if kind == "megaloc":
        sd = read_safetensors(WEIGHTS / "megaloc" / "model.safetensors", device)
        bb = {k[len("backbone."):]: v for k, v in sd.items() if k.startswith("backbone.")}
        bb["mask_token"] = net.backbone.mask_token.detach().clone()  # MegaLoc's DINOv2 copy drops the unused mask token
        hd = {k.replace("aggregator.agg.", "").replace("aggregator.linear.", "linear."): v
              for k, v in sd.items() if k.startswith("aggregator.")}
    else:
        sd = torch.load(WEIGHTS / kind / {"boq": "dinov2_12288.pth"}[kind],
                        map_location="cpu", weights_only=True, mmap=True)
        sd = {k: v.to(device) for k, v in sd.get("state_dict", sd).items()}
        pfx = {"boq": "backbone.dino."}[kind]
        bb = {k[len(pfx):]: v for k, v in sd.items() if k.startswith(pfx)}
        hd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
    unused = [k for k in sd if not k.startswith(("backbone.", "aggregator."))]
    assert not unused, f"{kind}: unexpected keys {unused[:5]}"
    net.backbone.load_state_dict(bb, strict=True)
    net.head.load_state_dict(hd, strict=True)
    del sd, bb, hd
    if variant == "nolin":
        net.head.linear = None
    elif variant.startswith("r"):
        net.head.linear = low_rank(net.head.linear, int(variant[1:]))
    n = sum(p.numel() for p in net.parameters())
    print(f"{kind}{'-' + variant if variant else ''}: {n / 1e6:.1f} M parameters", flush=True)
    return net


def load_photos(paths, hw, dev, opener=Image.open):
    """-> uint8 [n, 3, h, w] on the GPU, PIL bilinear resize (what transforms.Resize does in the submission)."""
    out = torch.empty(len(paths), 3, *hw, dtype=torch.uint8, device=dev)
    for i, p in enumerate(paths):
        im = opener(p).convert("RGB").resize(hw[::-1], Image.BILINEAR)
        out[i] = torch.from_numpy(np.asarray(im).copy()).permute(2, 0, 1)
    return out


@torch.no_grad()
def descriptors(net, photos, bs=32, up=None):
    """up: (h, w) to upsample the (already resized) input to inside the network, bilinear, like the package would."""
    dev = photos.device
    mean, std = torch.tensor(MEAN, device=dev).view(3, 1, 1), torch.tensor(STD, device=dev).view(3, 1, 1)
    out = []
    for i in range(0, len(photos), bs):
        x = (photos[i:i + bs].float().div(255) - mean) / std
        if up:
            x = F.interpolate(x, size=up, mode="bilinear", align_corners=False)
        out.append(net(x).float())
    return F.normalize(torch.cat(out).double().cpu(), dim=1)


def errors(f, fs, xy, ll, sll, masks, beta, k=TOP_K):
    out = {}
    for s in SPLITS:
        gm, qm = masks[s]
        out[s] = haversine_m(to_latlon(predict_xy(f[qm] @ f[gm].T, xy[gm], "mean", k, beta, None)), ll[qm])
    out["samples"] = haversine_m(to_latlon(predict_xy(fs @ f.T, xy, "mean", k, beta, None)), sll)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["megaloc", "boq"])
    p.add_argument("--sizes", nargs="+", default=["224x224"],
                   help="input height x width, e.g. 224x224; AxB@CxD = photos resized to AxB, then upsampled to CxD in the net")
    p.add_argument("--betas", nargs="+", type=float, default=[10, 30, 100, 300])
    p.add_argument("--ks", nargs="+", type=int, default=[TOP_K], help="how many top matches to average")
    p.add_argument("--save-feats", action="store_true", help="write vpr_runs/feats_<model>_<size>.pt")
    p.add_argument("--out", default="eval.json", help="results file in vpr_runs/")
    args = p.parse_args()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")

    rows = load_rows()
    ll = latlon(rows)
    xy = to_xy(ll)
    masks = splits(rows)
    with open(SAMPLES / "metadata.csv", newline="") as f:
        samp = list(csv.DictReader(f))
    sll = torch.tensor([[float(r["Latitude"]), float(r["Longitude"])] for r in samp], dtype=torch.float64)
    nets = {m: load_vpr(m, dev).eval() for m in args.models}
    out_dir = HERE / "vpr_runs"
    out_dir.mkdir(exist_ok=True)

    table = []
    for size in args.sizes:
        load, _, inner = size.partition("@")
        hw = tuple(int(v) for v in load.split("x"))
        up = tuple(int(v) for v in inner.split("x")) if inner else None
        t0 = time.time()
        photos = load_photos([r["path"] for r in rows], hw, dev)
        sphotos = load_photos([SAMPLES / r["file_name"] for r in samp], hw, dev, opener=pre.load_image)
        print(f"\n{size}: photos loaded in {time.time() - t0:.0f}s", flush=True)
        for m, net in nets.items():
            torch.cuda.synchronize()
            t0 = time.time()
            f = descriptors(net, photos, up=up)
            torch.cuda.synchronize()
            dt = time.time() - t0
            fs = descriptors(net, sphotos, up=up)
            if args.save_feats:
                torch.save({"files": [r["file_name"] for r in rows], "feats": f.float(), "sample_feats": fs.float()},
                           out_dir / f"feats_{m}_{size}.pt")
            for k, beta in [(k, b) for k in args.ks for b in args.betas]:
                e = errors(f, fs, xy, ll, sll, masks, beta, k)
                row = {"model": m, "size": size, "k": k, "beta": beta, "dim": f.shape[1], "gpu_s": round(dt, 1)}
                for s in SPLITS:
                    row[s] = round(e[s].mean().item(), 2)
                    row[s + "_median"] = round(e[s].median().item(), 2)
                    row[s + "_over50"] = round((e[s] > 50).float().mean().item(), 4)
                row["5fold"] = round(sum(row[s] for s in FOLDS) / 5, 2)
                row["cs"] = round((row["no_cloudy"] + row["no_sunny"]) / 2, 2)
                row["samples"] = round(e["samples"].mean().item(), 2)
                row["samples_errors"] = [round(v, 1) for v in e["samples"].tolist()]
                table.append(row)
                print(f"{m:8s} {size:8s} k {k:2d} beta {beta:5g}  5-fold {row['5fold']:6.2f}  holdouts {row['cs']:6.2f}  "
                      f"samples {row['samples']:6.2f}   folds " + " ".join(f"{row[s]:6.2f}" for s in FOLDS)
                      + f"   medians 5-fold {sum(row[s + '_median'] for s in FOLDS) / 5:5.2f} holdouts "
                      f"{(row['no_cloudy_median'] + row['no_sunny_median']) / 2:5.2f}   ({f.shape[1]}-d, {dt:.0f}s)", flush=True)
        del photos, sphotos
    with open(out_dir / args.out, "w", encoding="utf-8") as fh:
        json.dump(table, fh, indent=1)
    print(f"\nwrote {out_dir / args.out}")


if __name__ == "__main__":
    main()
