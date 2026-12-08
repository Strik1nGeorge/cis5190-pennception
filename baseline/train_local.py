"""Local training trial: the official ResNet-18 regressor, with optional on-the-fly augmentation.

Usage (inside 519_Dataset/baseline):
  uv run --no-project --with torch==2.9.1 --with torchvision==0.24.1 --with pandas --with pillow \
      python train_local.py --name aug --aug --epochs 30 --lr 3e-4 --cosine
Reads   ../dataset/train and ../dataset/val (metadata.csv + JPEGs) and keeps the decoded images in memory.
Writes  runs/<name>/result.json: the label statistics to paste into model.py, validation error after every epoch,
        one prediction per validation photo. Fold 0 and --all also write runs/<name>/model.pth (loads in model.py
        and eval_project_a.py).

Validation photos always go through preprocess.get_inference_transform(), the code the leaderboard runs.
--aug        every epoch each training photo gets a new random crop and colour change (nothing is written to disk).
--fold k     k = 1..4 pools both folders and holds out a different fifth of the places (rule in build_dataset.py);
             0 is the split on disk.
--holdout s  pools both folders and validates on every photo of session s (sunny, cloudy or 1121). sunny and
             cloudy cover the same perimeter, so holding one out measures seen places on an unseen day.
--all        trains on both folders with no validation, for the final submission; keep the epochs and learning
             rate that validation chose.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms

from model import ResNetGPSRegressor
from preprocess import IMAGE_MEAN, IMAGE_SIZE, IMAGE_STD, get_inference_transform

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from build_dataset import local_xy, val_stations  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", required=True)
p.add_argument("--aug", action="store_true")
p.add_argument("--epochs", type=int, default=10)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--cosine", action="store_true", help="cosine decay to zero; default is the official StepLR(5, 0.1)")
p.add_argument("--batch-size", type=int, default=32)
which = p.add_mutually_exclusive_group()
which.add_argument("--fold", type=int, default=0, choices=range(5))
which.add_argument("--holdout", help="session to validate on, e.g. cloudy")
which.add_argument("--all", action="store_true", help="train on every photo, no validation")
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()

plain = get_inference_transform()
augment = transforms.Compose([
    # the crop keeps roughly the photo's 3:4 shape and is then squashed to a square, as test photos are
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.5, 1.0), ratio=(0.64, 0.88)),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.02),
    transforms.ToTensor(),
    transforms.Normalize(IMAGE_MEAN, IMAGE_STD),
])

rows = []
for split in ("train", "val"):
    for r in csv.DictReader(open(ROOT / "dataset" / split / "metadata.csv")):
        r["split"] = split
        r["image"] = Image.open(ROOT / "dataset" / split / r["file_name"]).convert("RGB")
        r["x"] = plain(r["image"])
        r["y"] = [float(r["Latitude"]), float(r["Longitude"])]
        rows.append(r)
key = lambda r: (r["session"], r["device"], r["station"])
if args.all:
    train, val = rows, []
elif args.holdout:
    train = [r for r in rows if r["session"] != args.holdout]
    val = [r for r in rows if r["session"] == args.holdout]
    assert train and val, f"--holdout must be one of {sorted({r['session'] for r in rows})}"
else:
    held_out = val_stations({key(r): local_xy(*r["y"]) for r in rows}, args.fold)
    train = [r for r in rows if key(r) not in held_out]
    val = [r for r in rows if key(r) in held_out]
    if args.fold == 0:
        assert all(r["split"] == "train" for r in train) and all(r["split"] == "val" for r in val), "fold 0 must equal the split on disk"

torch.manual_seed(args.seed)
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
y_train = torch.tensor([r["y"] for r in train], dtype=torch.float64)
y_val = torch.tensor([r["y"] for r in val], dtype=torch.float64)
mean, std = y_train.mean(0), y_train.std(0, unbiased=False)  # label statistics, training photos only


def batches(part, size, shuffle=False, aug=False):
    order = torch.randperm(len(part)).tolist() if shuffle else range(len(part))
    for i in range(0, len(part), size):
        chunk = [part[j] for j in order[i:i + size]]
        x = torch.stack([augment(r["image"]) if aug else r["x"] for r in chunk])
        yield x.to(device), torch.tensor([r["y"] for r in chunk], dtype=torch.float64)


def haversine_m(a, b):
    """Metres between rows of two (n, 2) tensors of [lat, lon] in degrees."""
    a, b = torch.deg2rad(a), torch.deg2rad(b)
    h = torch.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + torch.cos(a[:, 0]) * torch.cos(b[:, 0]) * torch.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6_371_000 * torch.asin(torch.sqrt(h))


def predict(part):
    net.eval()
    with torch.no_grad():
        return torch.cat([net(x).cpu().double() * std + mean for x, _ in batches(part, 64)])


net = ResNetGPSRegressor(pretrained=True).to(device)
opt = torch.optim.Adam(net.parameters(), lr=args.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs) if args.cosine else torch.optim.lr_scheduler.StepLR(opt, 5, 0.1)
history, start = [], time.time()
for epoch in range(1, args.epochs + 1):
    net.train()
    losses = []
    for x, y in batches(train, args.batch_size, shuffle=True, aug=args.aug):
        loss = nn.functional.mse_loss(net(x), ((y - mean) / std).float().to(device))  # normalised targets, as in train.py
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    sched.step()
    val_m = haversine_m(predict(val), y_val).mean().item() if val else None
    history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses), "val_m": val_m, "seconds": time.time() - start})
    print(f"epoch {epoch}/{args.epochs}  train_loss {history[-1]['train_loss']:.4f}  " + (f"val {val_m:.2f} m  " if val else "") + f"{history[-1]['seconds']:.0f}s", flush=True)

out = Path("runs") / args.name
out.mkdir(parents=True, exist_ok=True)
if args.all or (args.fold == 0 and not args.holdout):
    torch.save(net.state_dict(), out / "model.pth")
result = {
    "args": vars(args), "device": str(device), "train_photos": len(train), "val_photos": len(val),
    "label_stats": {"lat_mean": mean[0].item(), "lat_std": std[0].item(), "lon_mean": mean[1].item(), "lon_std": std[1].item()},
    "history": history,
}
if val:
    pred = predict(val)
    err = haversine_m(pred, y_val)
    by_folder = {}
    for r, e in zip(val, err.tolist()):
        by_folder.setdefault(f"{r['session']}/{r['device']}", []).append(e)
    mean_only = haversine_m(mean.expand_as(y_val), y_val).mean().item()
    result.update({
        "val_m": err.mean().item(), "val_median_m": err.median().item(), "val_m_if_predicting_train_mean": mean_only,
        "val_m_by_folder": {k: sum(v) / len(v) for k, v in sorted(by_folder.items())},
        "predictions": [{"file_name": r["file_name"], "session": r["session"], "device": r["device"], "station": r["station"],
                         "lat": r["y"][0], "lon": r["y"][1], "pred_lat": q[0], "pred_lon": q[1], "err_m": e}
                        for r, q, e in zip(val, pred.tolist(), err.tolist())],
    })
    print(f"{args.name}: val {err.mean().item():.2f} m (median {err.median().item():.2f} m); predicting the training mean would give {mean_only:.2f} m")
else:
    print(f"{args.name}: trained on all {len(train)} photos; wrote {out / 'model.pth'}; label statistics for model.py are in result.json")
json.dump(result, open(out / "result.json", "w"), indent=1)
