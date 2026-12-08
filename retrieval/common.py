"""Shared helpers for the retrieval experiments: data loading, the splits, coordinates and distances.

Photos come straight from ../dataset (already upright, short side 448). The validation splits are the same ones
train_local.py uses, so the numbers are comparable with the regression runs in baseline/runs/:
  fold0..4   queries = the stations build_dataset.val_stations holds out for that fold (unseen places; nearest
             gallery station >= 6 m away), gallery = every other photo. fold0 is the split on disk
             (gallery = dataset/train, queries = dataset/val).
  no_<s>     gallery = every other session, queries = every photo of session s (sunny / cloudy / 1121)
"""
import csv
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent  # CIS5190_519_Dataset/
DATASET = ROOT / "dataset"
CACHE = HERE / "cache"
SESSIONS = ("cloudy", "sunny", "1121")
FOLDS = tuple(f"fold{k}" for k in range(5))
LAT0, LON0 = 39.9516, -75.1915  # local origin for metre coordinates; any nearby point works

sys.path.insert(0, str(ROOT))
from build_dataset import local_xy, val_stations  # noqa: E402  (the split rule, shared with train_local.py)


def load_rows():
    rows = []
    for split in ("train", "val"):
        with open(DATASET / split / "metadata.csv", newline="") as f:
            for r in csv.DictReader(f):
                r["split"] = split
                r["path"] = DATASET / split / r["file_name"]
                r["lat"], r["lon"] = float(r["Latitude"]), float(r["Longitude"])
                rows.append(r)
    return rows


def latlon(rows):
    return torch.tensor([[r["lat"], r["lon"]] for r in rows], dtype=torch.float64)


def to_xy(ll):
    """[n, 2] lat/lon degrees -> [n, 2] metres east/north of (LAT0, LON0)."""
    x = (ll[..., 1] - LON0) * 111_320 * math.cos(math.radians(LAT0))
    y = (ll[..., 0] - LAT0) * 110_540
    return torch.stack([x, y], -1)


def to_latlon(xy):
    lat = xy[..., 1] / 110_540 + LAT0
    lon = xy[..., 0] / (111_320 * math.cos(math.radians(LAT0))) + LON0
    return torch.stack([lat, lon], -1)


def haversine_m(a, b):
    """Metres between rows of two (n, 2) tensors of [lat, lon] in degrees (same formula as train_local.py)."""
    a, b = torch.deg2rad(a), torch.deg2rad(b)
    h = torch.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + torch.cos(a[:, 0]) * torch.cos(b[:, 0]) * torch.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6_371_000 * torch.asin(torch.sqrt(h))


def splits(rows):
    """name -> (gallery mask, query mask) as bool tensors."""
    key = lambda r: (r["session"], r["device"], r["station"])
    pos = {key(r): local_xy(r["lat"], r["lon"]) for r in rows}
    out = {}
    for k, name in enumerate(FOLDS):
        held = val_stations(pos, k)
        q = torch.tensor([key(r) in held for r in rows])
        out[name] = (~q, q)
    assert out["fold0"][1].tolist() == [r["split"] == "val" for r in rows], "fold 0 must equal the split on disk"
    sess = [r["session"] for r in rows]
    for s in SESSIONS:
        out[f"no_{s}"] = (torch.tensor([x != s for x in sess]), torch.tensor([x == s for x in sess]))
    return out
