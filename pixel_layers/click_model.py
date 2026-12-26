"""Click-guided pixel masks with a frozen visual encoder and a native RGBA path."""

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .dino_encoder import LocalDinoV2
from .model import SmallUNet


SIZE = 64
MAX_CLICKS = 32
BACKBONE_FILE = "dinov2-small.safetensors"
BACKBONE_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
ROWS, COLS = np.indices((SIZE, SIZE), dtype=np.float32)


def click_maps(clicks):
    """Return soft guides and exact seed maps for positive and negative clicks."""
    guides = np.zeros((4, SIZE, SIZE), dtype=np.float32)
    for x, y, positive in clicks:
        channel = 0 if positive else 1
        distance_squared = (COLS - x) ** 2 + (ROWS - y) ** 2
        np.maximum(guides[channel], np.exp(-distance_squared / (2 * 6 ** 2)), out=guides[channel])
        guides[channel + 2, y, x] = 1
    return guides


def normalize_rgba(pixels, device):
    rgba = pixels.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32) / 255
    return rgba.masked_fill(rgba[:, 3:4] == 0, 0)


@torch.no_grad()
def dino_features(encoder, rgba, *, detail=False):
    size = 448 if detail else 224
    enlarged = F.interpolate(rgba, (size, size), mode="nearest-exact")
    rgb = enlarged[:, :3] * enlarged[:, 3:4] + .5 * (1 - enlarged[:, 3:4])
    mean = rgb.new_tensor([.485, .456, .406])[None, :, None, None]
    std = rgb.new_tensor([.229, .224, .225])[None, :, None, None]
    tokens = encoder((rgb - mean) / std)
    grid = size // 14
    features = tokens.transpose(1, 2).reshape(len(rgba), 384, grid, grid)
    return F.avg_pool2d(features, 2) if detail else features


class ClickUNet(SmallUNet):
    def __init__(self):
        super().__init__()
        self.guidance = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.semantic = nn.Conv2d(384, 64, 1)
        self.embedding = nn.Conv2d(16, 16, 1)
        self.output = nn.Sequential(nn.Conv2d(21, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.guidance.weight)
        nn.init.zeros_(self.semantic.weight)
        nn.init.zeros_(self.semantic.bias)

    def forward(self, rgba, features, guides, previous):
        prompt = torch.cat((guides[:, :2], previous), dim=1)
        fine = self.enc1[0](rgba) + self.guidance(prompt)
        for layer in list(self.enc1)[1:]:
            fine = layer(fine)
        coarse = self.enc2(self.down(fine))
        middle = self.middle(self.down(coarse)) + self.semantic(features)
        decoded = self.dec2(torch.cat((self.up2(middle), coarse), dim=1))
        native = self.dec1(torch.cat((self.up1(decoded), fine), dim=1))

        embedding = F.normalize(self.embedding(native), dim=1, eps=1e-5)
        seeds = guides[:, 2:].flatten(2)
        prototypes = F.normalize(seeds @ embedding.flatten(2).transpose(1, 2), dim=2, eps=1e-5)
        agreement = (prototypes @ embedding.flatten(2)).reshape(len(rgba), 2, SIZE, SIZE)
        logits = self.output(torch.cat((native, prompt, agreement), dim=1))
        return logits[:, 0]


def accepted_mask(logits, rgba, guides):
    selected = (logits > 0) | (guides[:, 2] > 0)
    return selected & (guides[:, 3] == 0) & (rgba[:, 3] > 0)


def load_encoder(checkpoint: Path, device):
    return LocalDinoV2(checkpoint).eval().to(device)
