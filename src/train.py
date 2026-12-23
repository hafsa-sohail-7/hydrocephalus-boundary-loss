"""Train the same U-Net with 3 losses on 5 folds (15 runs). Run it again to resume after a stop."""
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import BATCH_SIZE, EPOCHS, LEARNING_RATE, NAMES, SEED
from src.dataset import Slices, fold_data, load_volumes
from src.losses import total_loss
from src.metrics import mean_dice, predict, slice_scores
from src.models import UNet


def save(obj, path):
    """Write to a temporary file first, so a stop cannot leave a broken file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def train_one(name, data, run, epochs, workers, device):
    val_loader = DataLoader(Slices(*data["val"][:2]), batch_size=32)
    test_loader = DataLoader(Slices(*data["test"][:2]), batch_size=32)
    torch.manual_seed(SEED)                         # same start for all three losses
    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    best, hist, start = -1.0, [], 0
    if os.path.exists(f"{run}/last.pt"):
        c = torch.load(f"{run}/last.pt", map_location=device, weights_only=True)
        model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"])
        best, hist, start = c["best"], c["hist"], c["epoch"]

    for ep in range(start, epochs):
        torch.manual_seed(SEED * 1000 + ep)         # same slice order for all losses
        loader = DataLoader(Slices(*data["train"][:2], aug=True), batch_size=BATCH_SIZE,
                            shuffle=True, num_workers=workers)
        model.train()
        tot = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            loss = total_loss(name, model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()
        vd = mean_dice(predict(model, val_loader, device), data["val"][1])
        hist.append([tot / len(loader), vd])
        if vd > best:                               # keep the best epoch by validation Dice
            best = vd
            save(model.state_dict(), f"{run}/best.pt")
        save({"model": model.state_dict(), "opt": opt.state_dict(), "best": best,
              "hist": hist, "epoch": ep + 1}, f"{run}/last.pt")
        print(f"{run} epoch {ep + 1}/{epochs} loss {hist[-1][0]:.4f} val Dice {vd:.4f}", flush=True)

    json.dump(hist, open(f"{run}/history.json", "w"))
    model.load_state_dict(torch.load(f"{run}/best.pt", map_location=device, weights_only=True))
    pred = predict(model, test_loader, device)
    np.save(f"{run}/test_scores.npy",
            np.array([slice_scores(p, g) for p, g in zip(pred, data["test"][1])]))


def main(processed, weights, epochs, workers):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using:", device)
    folds, volumes = load_volumes(processed)
    for i in range(len(folds)):
        data = fold_data(folds, volumes, i)
        for name in NAMES:
            run = f"{weights}/{name}_fold{i + 1}"
            os.makedirs(run, exist_ok=True)
            if os.path.exists(f"{run}/test_scores.npy"):
                print(run, "already finished")
                continue
            train_one(name, data, run, epochs, workers, device)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main(a.processed, a.weights, a.epochs, a.workers)
