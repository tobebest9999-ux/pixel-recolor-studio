from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import SmallUNet

LABELS = ("background", "other", "hair", "top", "footwear")
SIZE = (64, 64)


def rgba_pixels(image):
    if image.size != SIZE:
        raise ValueError("Expected a 64 x 64 image.")
    return np.array(image.convert("RGBA"), dtype=np.uint8)


class LayerPredictor:
    def __init__(self, checkpoint_path):
        self.model = SmallUNet()
        state = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        if torch.get_num_threads() > 4:
            torch.set_num_threads(4)

    @torch.inference_mode()
    def predict(self, image):
        pixels = rgba_pixels(image)
        visible = pixels[:, :, 3] > 0
        pixels[~visible] = 0
        channels = torch.from_numpy(pixels).permute(2, 0, 1)[None].float() / 255
        mask = (self.model(channels)[0, 1:].argmax(dim=0) + 1).numpy().astype(np.uint8)
        mask[~visible] = 0
        return mask


def export_layers(image, mask):
    pixels = rgba_pixels(image)
    visible = pixels[:, :, 3] > 0
    if mask.shape != visible.shape or np.any(~np.isin(mask[visible], range(1, len(LABELS)))):
        raise ValueError("Every visible pixel must belong to exactly one visible part.")
    layers = {}
    for label_id, name in enumerate(LABELS[1:], start=1):
        layer = np.zeros_like(pixels)
        selected = visible & (mask == label_id)
        layer[selected] = pixels[selected]
        layers[name] = Image.fromarray(layer)
    return layers
