import torch
import torch.nn as nn
from .geometry import rot6d_to_matrix


def mlp1d(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers += [nn.Conv1d(sizes[i], sizes[i + 1], 1), nn.BatchNorm1d(sizes[i + 1]), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers)


class PointEncoder(nn.Module):
    """PointNet-style encoder: shared per-point MLP then max-pool. Input (B, N, 3)."""

    def __init__(self, width=(64, 128, 256, 512)):
        super().__init__()
        self.local = mlp1d([3, width[0], width[1]])
        self.deep = mlp1d([width[1], width[2], width[3]])

    def forward(self, x, return_local=False):
        x = x.transpose(1, 2)
        loc = self.local(x)
        g = self.deep(loc).max(2).values
        return (g, loc) if return_local else g


class RegNet(nn.Module):
    """Predict a rigid transform (R, t) that maps `src` onto `tgt` from the two clouds directly."""

    def __init__(self):
        super().__init__()
        self.enc = PointEncoder()
        self.head = nn.Sequential(nn.Linear(1024, 512), nn.ReLU(inplace=True),
                                  nn.Linear(512, 256), nn.ReLU(inplace=True), nn.Linear(256, 9))
        with torch.no_grad():  # start at the identity transform
            self.head[-1].weight.mul_(0.01)
            self.head[-1].bias.copy_(torch.tensor([1., 0, 0, 0, 1, 0, 0, 0, 0]))

    def forward(self, src, tgt):
        f = torch.cat([self.enc(src), self.enc(tgt)], dim=1)
        o = self.head(f)
        return rot6d_to_matrix(o[:, :6]), o[:, 6:]


class SegNet(nn.Module):
    """Per-point tooth/gum classifier: local features concatenated with a global feature."""

    def __init__(self, n_classes=2):
        super().__init__()
        self.enc = PointEncoder()
        self.head = mlp1d([128 + 512, 256, 128])
        self.out = nn.Conv1d(128, n_classes, 1)

    def forward(self, x):
        g, loc = self.enc(x, return_local=True)
        f = torch.cat([loc, g[:, :, None].expand(-1, -1, loc.shape[2])], dim=1)
        return self.out(self.head(f))  # (B, classes, N)
