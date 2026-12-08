"""Leaderboard model: nearest-photo retrieval with a place-recognition descriptor (MegaLoc, BoQ or SALAD heads on DINOv2).

predict() turns each photo into a place-recognition descriptor, finds the most similar photos in our own gallery
(photos from dataset/, stored in model.pth together with their coordinates) and returns the similarity-weighted average
location of the top matches. Nothing is downloaded at evaluation time.

The ViT below is a minimal copy of the DINOv2 backbone (facebookresearch/dinov2, Apache-2.0). The aggregation heads are
re-implemented from the authors' code: SALAD (github.com/serizba/salad) and MegaLoc (github.com/gmberton/MegaLoc, MIT)
share the optimal-transport cluster head, BoQ (github.com/amaralibey/Bag-of-Queries, MIT) uses learnt queries.
build_vpr_submission.py fills in KIND, GALLERY_SIZE, DIM, BETA and INPUT_HW; buffer shapes must match model.pth.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable, List, Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torchvision import transforms

KIND = "boq"  # which aggregation head: megaloc, megaloc-nolin, boq or salad
GALLERY_SIZE = 1696  # photos in the gallery stored in model.pth
DIM = 12288  # descriptor size
TOP_K, BETA = 5, 100.0  # average the top 5 matches with weights softmax(BETA * cosine similarity)
INPUT_HW = (224, 224)  # input height, width, as the project requires; must match preprocess.py
NET_HW = None  # if set, (h, w): the 224 x 224 input is upsampled (bilinear) to this size inside the network
IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]
DEFAULT_WEIGHTS_PATH = Path(__file__).with_name("model.pth")


def get_inference_transform() -> transforms.Compose:
    return transforms.Compose([transforms.Resize(INPUT_HW), transforms.ToTensor(), transforms.Normalize(IMAGE_MEAN, IMAGE_STD)])


# ---------------------------------------------------------------- DINOv2 ViT-B/14 (same as the DINOv2 submission)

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
    GRID = 37  # the position embedding was trained for 518 x 518 inputs

    def __init__(self, embed_dim: int = 768, depth: int = 12, num_heads: int = 12) -> None:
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

    def tokens(self, x: torch.Tensor, final_norm: bool = True) -> torch.Tensor:
        t = self.patch_embed(x)
        t = torch.cat([self.cls_token.expand(len(t), -1, -1), t], 1) + self.pos_encoding(*x.shape[-2:]).to(t.dtype)
        for blk in self.blocks:
            t = blk(t)
        return self.norm(t) if final_norm else t


# ---------------------------------------------------------------- aggregation heads

def matching_probs(scores: torch.Tensor, dust_bin: torch.Tensor, iters: int = 3) -> torch.Tensor:
    """SALAD's soft assignment of n patch features to m clusters (Sinkhorn with a dustbin row) -> [B, m, n]."""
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
    def __init__(self, dim: int = 768, clusters: int = 64, cluster_dim: int = 128, token_dim: int = 256, mlp: int = 512,
                 out_dim: int | None = None) -> None:
        super().__init__()
        self.token_features = nn.Sequential(nn.Linear(dim, mlp), nn.ReLU(), nn.Linear(mlp, token_dim))
        self.cluster_features = nn.Sequential(nn.Conv2d(dim, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, cluster_dim, 1))
        self.score = nn.Sequential(nn.Conv2d(dim, mlp, 1), nn.Identity(), nn.ReLU(), nn.Conv2d(mlp, clusters, 1))
        self.dust_bin = nn.Parameter(torch.tensor(1.0))
        self.linear = nn.Linear(clusters * cluster_dim + token_dim, out_dim) if out_dim else None

    def forward(self, f: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        x = self.cluster_features(f).flatten(2)
        p = matching_probs(self.score(f).flatten(2), self.dust_bin)
        g = F.normalize(self.token_features(t), dim=-1)
        v = F.normalize(torch.einsum("bdn,bmn->bdm", x, p), dim=1).flatten(1)
        out = F.normalize(torch.cat([g, v], -1), dim=-1)
        return out if self.linear is None else F.normalize(self.linear(out), dim=-1)


class BoQBlock(nn.Module):
    def __init__(self, dim: int, queries: int, heads: int) -> None:
        super().__init__()
        self.encoder = nn.TransformerEncoderLayer(d_model=dim, nhead=heads, dim_feedforward=4 * dim, batch_first=True, dropout=0.0)
        self.queries = nn.Parameter(torch.zeros(1, queries, dim))
        self.self_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=heads, batch_first=True)
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor):
        x = self.encoder(x)
        q = self.queries.expand(len(x), -1, -1)
        q = self.norm_q(q + self.self_attn(q, q, q, need_weights=False)[0])
        return x, self.norm_out(self.cross_attn(q, x, x, need_weights=False)[0])


class BoQHead(nn.Module):
    def __init__(self, dim: int = 768, proj: int = 384, queries: int = 64, layers: int = 2, row_dim: int = 32) -> None:
        super().__init__()
        self.proj_c = nn.Conv2d(dim, proj, kernel_size=3, padding=1)
        self.norm_input = nn.LayerNorm(proj)
        self.boqs = nn.ModuleList([BoQBlock(proj, queries, proj // 64) for _ in range(layers)])
        self.fc = nn.Linear(layers * queries, row_dim)

    def forward(self, f: torch.Tensor, t: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm_input(self.proj_c(f).flatten(2).transpose(1, 2))
        outs = []
        for blk in self.boqs:
            x, out = blk(x)
            outs.append(out)
        return F.normalize(self.fc(torch.cat(outs, 1).transpose(1, 2)).flatten(1), dim=-1)


def make_head(kind: str) -> nn.Module:
    if kind.startswith("megaloc"):  # megaloc-nolin: without MegaLoc's last linear layer (16640-d descriptor)
        return SaladHead(cluster_dim=256, out_dim=None if kind.endswith("nolin") else 8448)
    return SaladHead() if kind == "salad" else BoQHead()


# ---------------------------------------------------------------- retrieval

class RetrievalNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = DinoViT()
        self.head = make_head(KIND)
        self.final_norm = not KIND.startswith("boq")  # BoQ reads the last block's tokens before the final LayerNorm
        self.register_buffer("gallery_feats", torch.zeros(GALLERY_SIZE, DIM, dtype=torch.float16))
        self.register_buffer("gallery_latlon", torch.zeros(GALLERY_SIZE, 2, dtype=torch.float64))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        if NET_HW is not None and tuple(x.shape[-2:]) != tuple(NET_HW):
            x = F.interpolate(x, size=NET_HW, mode="bilinear", align_corners=False)  # adds no detail, only more patches
        t = self.backbone.tokens(x, self.final_norm)
        h, w = x.shape[-2] // 14, x.shape[-1] // 14
        f = t[:, 1:].transpose(1, 2).reshape(len(t), -1, h, w)
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.head(f.float(), t[:, 0].float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sims = self.embed(x) @ self.gallery_feats.float().T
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
