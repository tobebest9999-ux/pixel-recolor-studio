"""Predict how far to apply a single corrective click, leaving the first mask unchanged."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from .detail import color_affinity
from .model import block
from .fusion import CorrectionPolicy
from .texture import TextureSpec

R = 18
SIDE = 2 * R + 1


def local_input(pixels, guides, past, experts, base, texture):
    """All confidence channels describe the direction requested by the current click."""
    seed = guides[:, 5:6]
    direction = seed.sum((2, 3), keepdim=True)
    sources = torch.cat((experts, base[:, None], texture[:, None]), 1)
    options = torch.sigmoid(sources * direction)
    color = color_affinity(pixels[:, :3], seed.abs())
    allowed = torch.where(direction > 0, 1. - past, past) * (pixels[:, 3:4] > 0)
    return torch.cat((pixels, guides, past, options, color, allowed,
                      direction.expand_as(past)), 1)


def crop(tensor, centers):
    """Integer indexing preserves pixel-grid alignment at corners and edges."""
    coords = torch.as_tensor(centers, device=tensor.device, dtype=torch.long)
    axis = torch.arange(SIDE, device=tensor.device)
    padded = F.pad(tensor, (R, R, R, R)).permute(0, 2, 3, 1)
    n = torch.arange(len(coords), device=tensor.device)
    y = coords[:, 1, None] + axis
    x = coords[:, 0, None] + axis
    return padded[n[:, None, None], y[:, :, None], x[:, None, :]].permute(0, 3, 1, 2)


class RepairNet(nn.Module):
    def __init__(self):
        super().__init__()
        axis = torch.arange(-R, R + 1, dtype=torch.float32)
        distance = torch.sqrt(axis[:, None] ** 2 + axis ** 2)
        self.register_buffer('distance', distance, persistent=False)
        self.start = block(23, 24)
        self.down = block(24, 40)
        self.context = block(40, 48)
        self.up = block(88, 32)
        self.end = block(56, 24)
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, patch):
        near = self.distance.expand(len(patch), 1, SIDE, SIDE)
        a = self.start(torch.cat((patch, near / R, torch.exp(-near / 3)), 1))
        b = self.down(F.max_pool2d(a, 2))
        c = self.context(F.max_pool2d(b, 2))
        d = self.up(torch.cat((b, F.interpolate(c, size=b.shape[-2:])), 1))
        out = self.end(torch.cat((a, F.interpolate(d, size=a.shape[-2:])), 1))
        return self.head(out)[:, 0]


def apply_repair(net, pixels, guides, past, experts, base, texture, clicks, probability):
    features = local_input(pixels, guides, past, experts, base, texture)
    centers = [cs[-1][:2] for cs in clicks]
    support = net(crop(features, centers)).sigmoid().cpu().numpy()
    result = probability.copy()
    for i, (x, y) in enumerate(centers):
        x0, y0 = max(0, x - R), max(0, y - R)
        x1, y1 = min(64, x + R + 1), min(64, y + R + 1)
        patch = support[i, y0-y+R:y1-y+R, x0-x+R:x1-x+R]
        result[i, y0:y1, x0:x1] = patch if clicks[i][-1][2] else 1. - patch
    return result


@dataclass(frozen=True)
class RepairSpec:
    base: TextureSpec
    checkpoint: Path
    policy: CorrectionPolicy

    def is_file(self):
        return self.base.is_file() and self.checkpoint.is_file()


def load_repair(manifest, base, texture_manifest):
    if not base or not manifest.is_file():
        return None
    cfg = json.loads(manifest.read_text(encoding='utf8'))
    if hashlib.sha256(texture_manifest.read_bytes()).hexdigest() != cfg['base']:
        raise ValueError('局部纠错配置与纹理模型不匹配。')
    step = cfg['step']
    if type(step) is not int or not 0 < step <= 100000:
        raise ValueError('局部纠错步数有误。')
    path = manifest.parent / f'step-{step}.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest() != cfg['sha256']:
        raise ValueError('局部纠错模型校验失败。')
    return RepairSpec(base, path, CorrectionPolicy(**cfg['policy']))
