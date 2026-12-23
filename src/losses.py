"""Dice, Boundary and distance-transform Hausdorff losses."""
import cv2
import numpy as np
import torch

from src.config import LAMBDA_BOUNDARY, LAMBDA_HAUSDORFF


def edt(m):
    """Exact Euclidean distance of each foreground pixel to the background."""
    return cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def signed_dist(m):
    """Signed distance map of a binary mask: negative inside, positive outside."""
    pos = m > 0.5
    if not pos.any():
        return np.zeros(m.shape, np.float32)
    return (edt(~pos) - (edt(pos) - 1) * pos).astype(np.float32)


def dist_maps(g):
    """Signed distance maps for a batch [B, 1, H, W]. Treated as constants."""
    a = g.detach().cpu().numpy()
    return torch.tensor(np.stack([signed_dist(m[0]) for m in a])[:, None], device=g.device)


def total_loss(name, logits, y):
    """Dice loss, plus the Boundary or Hausdorff term if the name asks for it."""
    p = torch.sigmoid(logits)
    inter, union = (p * y).sum((1, 2, 3)), p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    loss = (1 - (2 * inter + 1e-6) / (union + 1e-6)).mean()
    if name == 'dice_boundary':
        loss = loss + LAMBDA_BOUNDARY * (p * dist_maps(y)).mean()
    if name == 'dice_hausdorff':
        d2 = dist_maps(y) ** 2 + dist_maps((p > 0.5).float()) ** 2
        loss = loss + LAMBDA_HAUSDORFF * ((p - y) ** 2 * d2).mean()
    return loss
