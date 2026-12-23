"""Augmentation, dataset and fold loading."""
import json

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def rnd(lo=0.0, hi=1.0):
    return lo + (hi - lo) * torch.rand(1).item()


def warp(x, y, mx, my):
    return (cv2.remap(x, mx, my, cv2.INTER_LINEAR), cv2.remap(y, mx, my, cv2.INTER_NEAREST))


def augment(x, y):
    """Rotation 15 deg (p=0.5), elastic alpha 30 sigma 5 (p=0.3), contrast (p=0.3)."""
    n = x.shape[0]
    if rnd() < 0.5:
        M = cv2.getRotationMatrix2D(((n - 1) / 2, (n - 1) / 2), rnd(-15, 15), 1)
        x = cv2.warpAffine(x, M, (n, n), flags=cv2.INTER_LINEAR)
        y = cv2.warpAffine(y, M, (n, n), flags=cv2.INTER_NEAREST)
    if rnd() < 0.3:
        gx, gy = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32))
        dx, dy = [cv2.GaussianBlur((torch.rand(n, n) * 2 - 1).numpy(), (0, 0), 5) * 30
                  for _ in range(2)]
        x, y = warp(x, y, gx + dx, gy + dy)
    if rnd() < 0.3:
        x = x * (1 + rnd(-0.2, 0.2)) + rnd(-0.2, 0.2)   # no clipping
    return x, y


class Slices(Dataset):
    """One item = one 2D slice and its mask, both with shape [1, H, W]."""

    def __init__(self, X, Y, aug=False):
        self.X, self.Y, self.aug = X, Y, aug

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x, y = self.X[i], self.Y[i]
        if self.aug:
            x, y = augment(x, y)
        return torch.tensor(x[None], dtype=torch.float32), torch.tensor(y[None], dtype=torch.float32)


def load_volumes(processed):
    """Returns the folds and {subject: (images, masks)}."""
    folds = json.load(open(f"{processed}/folds.json"))
    volumes = {}
    for sid in sorted(s for f in folds for s in f["test"]):
        d = np.load(f"{processed}/{sid}.npz")
        volumes[sid] = (d["X"].astype(np.float32), d["Y"])
    return folds, volumes


def fold_data(folds, volumes, i):
    """Images, masks and subject ids of the train, val and test part of fold i (from 0)."""
    return {part: (np.concatenate([volumes[s][0] for s in names]),
                   np.concatenate([volumes[s][1] for s in names]),
                   np.repeat(names, [len(volumes[s][0]) for s in names]))
            for part, names in folds[i].items()}
