"""Make 2D slices and ventricle masks from OASIS-3 FreeSurfer outputs, and the 5 folds.

Expects brainmask.mgz and aparc+aseg.mgz for each subject somewhere under data/raw/<SESSION>/.
Mask = FreeSurfer labels 4 and 43 (left and right lateral ventricles).
"""
import argparse
import json
import os
import re
from collections import defaultdict

import cv2
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from sklearn.model_selection import KFold, train_test_split

from src.config import N_FOLDS, SEED, SIZE

FILES = ("brainmask.mgz", "aparc+aseg.mgz")


def find_scans(raw):
    """One complete scan (both files) per subject."""
    found = defaultdict(dict)
    for folder, _, files in os.walk(raw):
        sid = re.search(r"OAS3\d{4}", folder)
        if sid:
            for f in FILES:
                p = os.path.join(folder, f)
                if f in files and os.path.getsize(p) > 0:
                    found[(sid.group(), folder)][f] = p
    scans = {}
    for (sid, _), paths in sorted(found.items()):
        if len(paths) == 2 and sid not in scans:
            scans[sid] = paths
    return scans


def preprocess_volume(paths):
    img = nib.load(paths['brainmask.mgz']).get_fdata().astype(np.float32)
    seg = nib.load(paths['aparc+aseg.mgz']).get_fdata()
    mask = ((seg == 4) | (seg == 43)).astype(np.uint8)
    brain = img > 0
    lo, hi = np.percentile(img[brain], (1, 99))
    img = np.clip(img, lo, hi)
    img = (img - img[brain].mean()) / (img[brain].std() + 1e-8)
    img[~brain] = 0
    X, Y = [], []
    for k in range(img.shape[2]):
        m = mask[32:224, 32:224, k]
        if m.sum() < 20:
            continue
        x = cv2.resize(img[32:224, 32:224, k], (SIZE, SIZE), interpolation=cv2.INTER_AREA)
        y = cv2.resize(m, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST)
        X.append(x.T.astype(np.float16))
        Y.append(y.T)
    return np.array(X), np.array(Y)


def make_folds(subjects):
    """5 folds by subject. Every subject is tested exactly once."""
    folds = []
    for a, b in KFold(N_FOLDS, shuffle=True, random_state=SEED).split(subjects):
        train, val = train_test_split([subjects[i] for i in a], random_state=SEED,
                                      test_size=max(1, round(0.1 * len(subjects))))
        folds.append({"train": sorted(train), "val": sorted(val), "test": [subjects[i] for i in b]})
    assert sorted(s for f in folds for s in f["test"]) == subjects
    for f in folds:
        assert len(set(f["train"]) | set(f["val"]) | set(f["test"])) == len(subjects)
        assert sum(map(len, f.values())) == len(subjects)
    return folds


def summary_grid(volumes, path):
    """Five sample slices with their masks."""
    fig, ax = plt.subplots(2, 5, figsize=(15, 6.5))
    for j, (sid, (X, Y)) in enumerate(volumes.items()):
        i = np.argmax(Y.sum(axis=(1, 2)))
        ax[0, j].imshow(X[i].astype(np.float32), cmap="gray"); ax[0, j].set_title(f"Sample {j + 1}: {sid}")
        ax[1, j].imshow(Y[i], cmap="gray"); ax[1, j].set_title("Ground truth")
    for a in ax.ravel():
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def main(raw, out, results):
    os.makedirs(out, exist_ok=True)
    os.makedirs(results, exist_ok=True)
    scans = find_scans(raw)
    subjects = sorted(scans)
    print("Subjects found:", len(subjects))
    folds = make_folds(subjects)
    json.dump(folds, open(f"{out}/folds.json", "w"), indent=1)

    samples, slices = {}, 0
    for sid in subjects:
        X, Y = preprocess_volume(scans[sid])
        assert len(X), f"No ventricle found in {sid}"
        np.savez_compressed(f"{out}/{sid}.npz", X=X, Y=Y)
        slices += len(X)
        if len(samples) < 5:
            samples[sid] = (X, Y)
    print("Total slices:", slices)
    summary_grid(samples, f"{results}/data_summary_grid_real.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.raw, a.out, a.results)
