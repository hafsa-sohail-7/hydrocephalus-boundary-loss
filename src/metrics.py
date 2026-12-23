"""Overlap and boundary metrics for one slice, and model prediction."""
import cv2
import numpy as np
import torch
from scipy.spatial.distance import directed_hausdorff

from src.losses import edt


def edge(m):
    """Border pixels of a binary mask."""
    return (m > 0) & (cv2.erode(m, np.ones((3, 3), np.uint8), borderValue=0) == 0)


def slice_scores(p, g):
    """Dice, IoU, HD, HD95, ASSD (pixels), TP, FP, FN, TN for one slice."""
    tp, fp = int((p & g).sum()), int((p & (1 - g)).sum())
    fn = int(((1 - p) & g).sum())
    hd = hd95 = assd = np.nan                       # not defined if one mask is empty
    if p.any() and g.any():
        a, b = np.argwhere(p), np.argwhere(g)
        hd = max(directed_hausdorff(a, b)[0], directed_hausdorff(b, a)[0])
        ep, eg = edge(p), edge(g)
        d1, d2 = edt(~eg)[ep], edt(~ep)[eg]
        hd95 = max(np.percentile(d1, 95), np.percentile(d2, 95))
        assd = (d1.sum() + d2.sum()) / (len(d1) + len(d2))
    return [(2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6), (tp + 1e-6) / (tp + fp + fn + 1e-6),
            hd, hd95, assd, tp, fp, fn, p.size - tp - fp - fn]


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    return np.concatenate([(torch.sigmoid(model(x.to(device))) > 0.5)[:, 0].cpu().numpy()
                           for x, _ in loader]).astype(np.uint8)


def mean_dice(pred, gt):
    i, s = (pred & gt).sum((1, 2)), pred.sum((1, 2)) + gt.sum((1, 2))
    return float(((2 * i + 1e-6) / (s + 1e-6)).mean())
