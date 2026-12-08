"""The ResNet-50 version of BoQ as an extra descriptor (2026-12-07), for the comparison with MegaLoc and as a possible
small partner for it (partner_eval.py).

  boqr50       BoQ, ResNet-50 version (Ali-bey, Chaib-draa & Giguere, CVPR 2024; github.com/amaralibey/Bag-of-Queries)
               vpr_weights/boq/resnet50_16384.pth                          95,610,672 B, sha256 4691d154...

The file was downloaded from the authors' GitHub release (v1.0) on 2026-12-07. As in vpr.py, the network is
re-implemented here (torchvision's ResNet-50 plus the authors' head, read from their code, not run) and the weights
are read as plain tensors (torch.load(weights_only=True)), so no code from the download runs.

BoQ (ResNet-50): ResNet-50 up to layer3 (1024 channels, stride 16), then vpr.py's Bag-of-Queries head with a 3 x 3
convolution to 512 channels, 64 queries, 2 blocks and 32 rows (16384-d descriptor). It was trained on GSV-Cities at
320 x 320. Here it sees the 224 x 224 input the project requires.

Usage (inside CIS5190_519_Dataset/retrieval, with the .venv-gpu python):  python cnn_vpr.py
caches vpr_runs/feats_<kind>_224x224.pt (the 1,696 photos and the course's 10 samples, the format of vpr.py's
--save-feats) and vpr_runs/feats_<kind>_224x224_<view>.pt (the 4 gallery crops, the format of gallery_aug.py).
"""
import csv

import torch
import torchvision
from PIL import Image
from torch import nn

import vpr
from common import HERE, load_rows
from gallery_aug import VIEWS as VIEW_SPECS
from gallery_aug import make_view

KINDS = ["boqr50"]
FILES = {"boqr50": "boq/resnet50_16384.pth"}
VIEWS = ["c80", "c65", "l80", "r80"]


def resnet50_trunk():
    """torchvision's ResNet-50 up to layer3, without pooling and classifier (children 0, 1, 4, 5, 6)."""
    r = torchvision.models.resnet50(weights=None)
    return nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3)


class BoQResNet(nn.Module):
    """BoQ with its ResNet-50 backbone cropped after layer3."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Module()
        self.backbone.net = resnet50_trunk()
        self.aggregator = vpr.BoQHead(dim=1024, proj=512, queries=64, layers=2, row_dim=32)

    def forward(self, x):
        f = self.backbone.net(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.aggregator(f.float())


def load_cnn(kind, device="cpu"):
    assert kind == "boqr50", kind
    net = BoQResNet()
    sd = torch.load(vpr.WEIGHTS / FILES[kind], map_location="cpu", weights_only=True)
    net.load_state_dict(sd, strict=True)
    print(f"{kind}: {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters", flush=True)
    return net.to(device).eval()


def main():
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device("cuda")
    rows = load_rows()
    files = [r["file_name"] for r in rows]
    with open(vpr.SAMPLES / "metadata.csv", newline="") as fh:
        samp = list(csv.DictReader(fh))
    photos = {"plain": vpr.load_photos([r["path"] for r in rows], (224, 224), dev)}
    for v in VIEWS:
        photos[v] = torch.empty(len(rows), 3, 224, 224, dtype=torch.uint8, device=dev)
    for i, r in enumerate(rows):
        im = Image.open(r["path"]).convert("RGB")
        for v in VIEWS:
            photos[v][i] = make_view(im, VIEW_SPECS[v])
    sphotos = vpr.load_photos([vpr.SAMPLES / r["file_name"] for r in samp], (224, 224), dev, opener=vpr.pre.load_image)
    for kind in KINDS:
        net = load_cnn(kind, dev)
        f, fs = vpr.descriptors(net, photos["plain"]), vpr.descriptors(net, sphotos)
        torch.save({"files": files, "feats": f.float(), "sample_feats": fs.float()},
                   HERE / "vpr_runs" / f"feats_{kind}_224x224.pt")
        for v in VIEWS:
            torch.save({"files": files, "feats": vpr.descriptors(net, photos[v]).half()},
                       HERE / "vpr_runs" / f"feats_{kind}_224x224_{v}.pt")
        print(f"{kind}: cached {tuple(f.shape)} plus {len(VIEWS)} crops and {len(samp)} samples", flush=True)
        del net
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
