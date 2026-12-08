"""Leaderboard preprocessing for the retrieval model: upright photo -> 224 x 224 normalised tensor.

The photo handling (EXIF rotation, sideways photos without a rotation tag) is copied from baseline/preprocess.py,
which was checked to give the same error on dataset/ photos and on the original phone files.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from PIL import Image, ImageOps
from torchvision import transforms

INPUT_HW = (224, 224)  # must match model.py
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize(INPUT_HW), transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])


def load_image(path: str | Path) -> Image.Image:
    """Open a photo the way dataset/ stores it: upright, RGB."""
    image = Image.open(path)
    tagged = image.getexif().get(0x0112) is not None
    image = ImageOps.exif_transpose(image)
    if not tagged and image.width > image.height:
        image = image.transpose(Image.ROTATE_270)  # sideways sensor image whose rotation tag was stripped
    return image.convert("RGB")


def _locate_csv(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def _resolve_column(columns: List[str], aliases: List[str]) -> str:
    for alias in aliases:
        if alias in columns:
            return alias
    raise KeyError(f"Could not find any of the columns {aliases} in {columns}")


def prepare_data(path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Read a metadata CSV (or a folder containing one) -> (X [n, 3, 224, 224], y [n, 2] raw lat/lon degrees)."""
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    columns = df.columns.tolist()
    image_col = _resolve_column(columns, ["image_path", "filepath", "image", "path", "file_name"])
    lat_col = _resolve_column(columns, ["Latitude", "latitude", "lat"])
    lon_col = _resolve_column(columns, ["Longitude", "longitude", "lon"])

    transform = get_inference_transform()
    inputs, targets = [], []
    for _, row in df.iterrows():
        image_path = Path(str(row[image_col]))
        if not image_path.is_absolute():
            image_path = (csv_path.parent / image_path).resolve()
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        inputs.append(transform(load_image(image_path)))
        targets.append([float(row[lat_col]), float(row[lon_col])])
    if not inputs:
        raise ValueError(f"No samples found in {csv_path}")
    return torch.stack(inputs), torch.tensor(targets, dtype=torch.float64)
