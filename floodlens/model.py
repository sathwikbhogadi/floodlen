"""Small four-channel U-Net; no external model weights."""
import torch
from torch import nn
from torch.nn import functional as F


def block(inputs, outputs):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, padding=1),
                         nn.GroupNorm(4, outputs), nn.ReLU(),
                         nn.Conv2d(outputs, outputs, 3, padding=1),
                         nn.GroupNorm(4, outputs), nn.ReLU())


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1, self.enc2 = block(4, 24), block(24, 48)
        self.center = block(48, 96)
        self.dec2, self.dec1 = block(144, 48), block(72, 24)
        self.head = nn.Conv2d(24, 1, 1)

    def forward(self, x):
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.center(F.max_pool2d(b, 2))
        c = self.dec2(torch.cat([F.interpolate(c, size=b.shape[-2:], mode="bilinear", align_corners=False), b], 1))
        c = self.dec1(torch.cat([F.interpolate(c, size=a.shape[-2:], mode="bilinear", align_corners=False), a], 1))
        return self.head(c).squeeze(1)
