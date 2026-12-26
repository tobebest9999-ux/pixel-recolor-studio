"""Inference-only DINOv2-S using the verified official safetensors checkpoint."""

import json
import struct

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class LocalDinoV2(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        with checkpoint.open("rb") as stream:
            header_bytes = struct.unpack("<Q", stream.read(8))[0]
            header = json.loads(stream.read(header_bytes))
            data = memoryview(stream.read())
        for key, descriptor in header.items():
            if key == "__metadata__":
                continue
            if descriptor["dtype"] != "F32":
                raise ValueError(f"Unexpected checkpoint dtype for {key}")
            start, end = descriptor["data_offsets"]
            value = np.frombuffer(data[start:end], dtype="<f4").copy().reshape(descriptor["shape"])
            self.register_parameter(key.replace(".", "__"), nn.Parameter(torch.from_numpy(value), requires_grad=False))

    def weight(self, name):
        return self.get_parameter(name.replace(".", "__"))

    def linear(self, value, name):
        return F.linear(value, self.weight(name + ".weight"), self.weight(name + ".bias"))

    def norm(self, value, name):
        return F.layer_norm(value, (384,), self.weight(name + ".weight"), self.weight(name + ".bias"), 1e-6)

    def block(self, value, index):
        name = f"encoder.layer.{index}"
        batch, length, _ = value.shape
        normalized = self.norm(value, name + ".norm1")
        attention = name + ".attention.attention"
        projections = [self.linear(normalized, attention + "." + term).reshape(batch, length, 6, 64).transpose(1, 2)
                       for term in ("query", "key", "value")]
        context = F.scaled_dot_product_attention(*projections).transpose(1, 2).reshape(batch, length, 384)
        value = value + self.linear(context, name + ".attention.output.dense") * self.weight(name + ".layer_scale1.lambda1")
        normalized = self.norm(value, name + ".norm2")
        hidden = F.gelu(self.linear(normalized, name + ".mlp.fc1"))
        return value + self.linear(hidden, name + ".mlp.fc2") * self.weight(name + ".layer_scale2.lambda1")

    def forward(self, pixel_values):
        projection = "embeddings.patch_embeddings.projection"
        patches = F.conv2d(pixel_values, self.weight(projection + ".weight"), self.weight(projection + ".bias"), stride=14)
        batch, _, height, width = patches.shape
        pos = self.weight("embeddings.position_embeddings")
        patch_pos = pos[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, (height, width), mode="bicubic", align_corners=False)
        cls = self.weight("embeddings.cls_token") + pos[:, :1]
        value = torch.cat((cls.expand(batch, -1, -1), (patches + patch_pos).flatten(2).transpose(1, 2)), dim=1)
        for index in range(12):
            value = self.block(value, index)
        return self.norm(value, "layernorm")[:, 1:]
