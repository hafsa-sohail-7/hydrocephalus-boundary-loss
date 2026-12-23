"""2D U-Net used for all experiments (only the loss function changes)."""
import torch
import torch.nn as nn


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """Three encoder levels (16, 32, 64), 128-channel bottleneck, symmetric decoder."""

    def __init__(self):
        super().__init__()
        self.e1, self.e2, self.e3 = block(1, 16), block(16, 32), block(32, 64)
        self.mid = block(64, 128)
        self.pool = nn.MaxPool2d(2)
        self.u3 = nn.ConvTranspose2d(128, 64, 2, 2); self.d3 = block(128, 64)
        self.u2 = nn.ConvTranspose2d(64, 32, 2, 2); self.d2 = block(64, 32)
        self.u1 = nn.ConvTranspose2d(32, 16, 2, 2); self.d1 = block(32, 16)
        self.out = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        e3 = self.e3(self.pool(e2))
        m = self.mid(self.pool(e3))
        d3 = self.d3(torch.cat([self.u3(m), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)
