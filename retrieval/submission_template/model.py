"""Leaderboard model: nearest-photo retrieval with DINOv2 features (steps 2 and 3 of Jiahao's training guide).

predict() turns each photo into a DINOv2 descriptor, finds the most similar photos in our own gallery (photos from
dataset/, stored in model.pth together with their coordinates) and returns the similarity-weighted average location
of the top matches. The backbone weights in model.pth are either the DINOv2 release or our copy of it fine-tuned on
dataset/ (retrieval/train.py). Nothing is downloaded at evaluation time.

The ViT below is a minimal copy of the DINOv2 backbone (facebookresearch/dinov2, Apache-2.0) so that only torch is
needed. build_submission.py fills in ARCH and GALLERY_SIZE; buffer shapes must match model.pth for it to load.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms

ARCH = dict(embed_dim=768, depth=12, num_heads=12)  # ViT-B/14
GALLERY_SIZE = 1696  # photos in the gallery stored in model.pth
TOP_K, BETA = 5, 100.0  # average the top 5 matches with weights softmax(BETA * cosine similarity)
INPUT_HW = (224, 224)  # both sides multiples of the 14-pixel patch
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pth")


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize(INPUT_HW), transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).unbind(2)
        x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class LayerScale(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.ls1 = LayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, 4 * dim)
        self.ls2 = LayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=14, stride=14)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class DinoViT(nn.Module):
    """DINOv2 ViT/14 backbone (no registers); returns the normalised class token and the mean patch token."""

    GRID = 37  # the position embedding was trained for 518 x 518 inputs

    def __init__(self, embed_dim: int, depth: int, num_heads: int) -> None:
        super().__init__()
        self.patch_embed = PatchEmbed(embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + self.GRID * self.GRID, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))  # unused; keeps the checkpoint keys identical
        self.blocks = nn.ModuleList([Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def pos_encoding(self, h: int, w: int) -> torch.Tensor:
        pos = self.pos_embed.float()
        h0, w0 = h // 14, w // 14
        if h0 == w0 == self.GRID:
            return pos
        m = self.GRID
        patch = F.interpolate(pos[:, 1:].reshape(1, m, m, -1).permute(0, 3, 1, 2), mode="bicubic", antialias=False,
                              scale_factor=((h0 + 0.1) / m, (w0 + 0.1) / m))  # same call as the original code
        assert patch.shape[-2:] == (h0, w0)
        return torch.cat([pos[:, :1], patch.permute(0, 2, 3, 1).reshape(1, h0 * w0, -1)], 1)

    def forward(self, x: torch.Tensor):
        t = self.patch_embed(x)
        t = torch.cat([self.cls_token.expand(len(t), -1, -1), t], 1) + self.pos_encoding(*x.shape[-2:]).to(t.dtype)
        for blk in self.blocks:
            t = blk(t)
        t = self.norm(t)
        return t[:, 0], t[:, 1:].mean(1)


class RetrievalNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = DinoViT(**ARCH)
        self.register_buffer("gallery_feats", torch.zeros(GALLERY_SIZE, 2 * ARCH["embed_dim"]))
        self.register_buffer("gallery_latlon", torch.zeros(GALLERY_SIZE, 2, dtype=torch.float64))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        cls, mean = self.backbone(x)
        return F.normalize(torch.cat([F.normalize(cls, dim=1), F.normalize(mean, dim=1)], 1), dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sims = self.embed(x) @ self.gallery_feats.T
        top = sims.topk(TOP_K, dim=1)
        w = torch.softmax(BETA * top.values.double(), dim=1)
        return (w.unsqueeze(-1) * self.gallery_latlon[top.indices]).sum(1)  # [B, 2] latitude, longitude


class Model(nn.Module):
    def __init__(self, weights_path: str | Path | None = None, device: str | torch.device | None = None, *args,
                 **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_inference_transform()
        self.model = RetrievalNet().to(self.device)
        path = Path(weights_path) if weights_path else DEFAULT_WEIGHTS_PATH
        if path.exists():
            self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()

    def eval(self) -> "Model":
        self.model.eval()
        return self

    def _prepare_tensor(self, sample: Any) -> torch.Tensor:
        if isinstance(sample, torch.Tensor):
            return sample
        if isinstance(sample, (str, Path)):
            return self.transform(Image.open(sample).convert("RGB"))
        if isinstance(sample, Image.Image):
            return self.transform(sample.convert("RGB"))
        if isinstance(sample, dict):
            for key in ("image", "input"):
                if key in sample:
                    return self._prepare_tensor(sample[key])
        if isinstance(sample, Sequence) and sample:
            return self._prepare_tensor(sample[0])
        raise TypeError(f"Unsupported sample type: {type(sample)}")

    def predict(self, batch: Iterable[Any]) -> List[List[float]]:
        x = torch.stack([self._prepare_tensor(s) for s in batch]).to(self.device)
        with torch.no_grad():
            return self.model(x).cpu().tolist()


def get_model() -> Model:
    return Model()
