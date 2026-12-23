"""Qualitative figure: predictions, error maps and Grad-CAM for three test subjects of fold 1."""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.config import NAMES
from src.dataset import fold_data, load_volumes
from src.models import UNet


def gradcam(model, x):
    """Grad-CAM of the last decoder block. Returns the map and the predicted mask."""
    feats = {}
    hook = model.d1.register_forward_hook(lambda mod, i, o: feats.update(a=o))
    out = model(x.clone().requires_grad_(True))
    hook.remove()
    pred = (torch.sigmoid(out) > 0.5).float()
    g = torch.autograd.grad((out * pred).sum(), feats['a'])[0]
    cam = torch.relu((g.mean((2, 3), keepdim=True) * feats['a']).sum(1))[0].detach().cpu().numpy()
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8), pred[0, 0].cpu().numpy()


def main(processed, weights, results):
    os.makedirs(results, exist_ok=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    folds, volumes = load_volumes(processed)
    models = {}
    for k in NAMES:                                     # figure uses fold 1
        models[k] = UNet().to(device)
        models[k].load_state_dict(torch.load(f'{weights}/{k}_fold1/best.pt', map_location=device,
                                             weights_only=True))
        models[k].eval()
    Xte, Yte, ids_test = fold_data(folds, volumes, 0)['test']
    fig, ax = plt.subplots(3, 10, figsize=(32, 11.6))
    for r, sid in enumerate(folds[0]['test'][:3]):         # first 3 test people of fold 1, not hand-picked
        idx = np.where(ids_test == sid)[0]
        i = idx[np.argmax(Yte[idx].sum((1, 2)))]
        gt = Yte[i]
        ax[r, 0].imshow(Xte[i], cmap='gray'); ax[r, 0].contour(gt, [0.5], colors='lime')
        ax[r, 0].set_title(f'Input + ground truth\n{sid}')
        for c, k in enumerate(NAMES):
            cam, p = gradcam(models[k], torch.tensor(Xte[i][None, None]).to(device))
            ax[r, 1 + c].imshow(Xte[i], cmap='gray'); ax[r, 1 + c].contour(gt, [0.5], colors='lime', linewidths=1)
            if p.any():
                ax[r, 1 + c].contour(p, [0.5], colors='red', linewidths=1)
            ax[r, 1 + c].set_title(f'{NAMES[k]}\n(green=truth, red=pred)')
            e = np.zeros(gt.shape + (3,))
            e[(p == 1) & (gt == 1)] = 1
            e[(p == 1) & (gt == 0)] = [1, 0, 0]
            e[(p == 0) & (gt == 1)] = [0, 0.4, 1]
            ax[r, 4 + c].imshow(e); ax[r, 4 + c].set_title(f'Error map: {NAMES[k]}\n(red=extra, blue=missed)')
            ax[r, 7 + c].imshow(Xte[i], cmap='gray'); ax[r, 7 + c].imshow(cam, cmap='jet', alpha=0.45)
            ax[r, 7 + c].set_title(f'Grad-CAM\n{NAMES[k]}')
    for a in ax.ravel():
        a.axis('off')
    plt.tight_layout(); plt.savefig(f'{results}/qualitative_gradcam.png', dpi=200, bbox_inches='tight'); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.processed, a.weights, a.results)
