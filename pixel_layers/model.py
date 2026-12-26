import torch
from torch import nn


def block(channels_in, channels_out):
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
    )


class SmallUNet(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.enc1 = block(4, width)
        self.enc2 = block(width, 2 * width)
        self.middle = block(2 * width, 4 * width)
        self.down = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(4 * width, 2 * width, 2, stride=2)
        self.dec2 = block(4 * width, 2 * width)
        self.up1 = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.dec1 = block(2 * width, width)
        self.output = nn.Conv2d(width, 5, 1)

    def forward(self, pixels):
        first = self.enc1(pixels)
        second = self.enc2(self.down(first))
        middle = self.middle(self.down(second))
        decoded = self.dec2(torch.cat((self.up2(middle), second), dim=1))
        return self.output(self.dec1(torch.cat((self.up1(decoded), first), dim=1)))


def visible_boundaries(labels):
    """Both sides of each horizontal or vertical contact between visible parts."""
    mask = torch.zeros_like(labels, dtype=torch.bool)
    left, right = labels[:, :, :-1], labels[:, :, 1:]
    top, bottom = labels[:, :-1, :], labels[:, 1:, :]
    horizontal = (left != right) & (left != 0) & (right != 0)
    vertical = (top != bottom) & (top != 0) & (bottom != 0)
    mask[:, :, :-1] |= horizontal
    mask[:, :, 1:] |= horizontal
    mask[:, :-1, :] |= vertical
    mask[:, 1:, :] |= vertical
    return mask
