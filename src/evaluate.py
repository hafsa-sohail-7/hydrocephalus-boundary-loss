"""Tables, p-values, confusion matrices and training curves from the 15 finished runs."""
import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.config import NAMES
from src.dataset import load_volumes

COLS = ['Dice', 'IoU', 'HD', 'HD95', 'ASSD', 'TP', 'FP', 'FN', 'TN']


def ms(scores, m, digits):
    """Mean and SD over subjects."""
    v = scores[:, m]
    return f'{np.nanmean(v):.{digits}f} ± {np.nanstd(v, ddof=1):.{digits}f}'


def main(processed, weights, results):
    os.makedirs(results, exist_ok=True)
    folds, volumes = load_volumes(processed)
    test_ids = [np.repeat(f['test'], [len(volumes[s][0]) for s in f['test']]) for f in folds]
    raw = {k: [np.load(f'{weights}/{k}_fold{i + 1}/test_scores.npy') for i in range(len(folds))] for k in NAMES}

    # Per person: average the slices. Shape of each array: people x 5 metrics.
    who = [(i, s) for i, f in enumerate(folds) for s in f['test']]
    person = {k: np.array([np.nanmean(v[i][test_ids[i] == s][:, :5], axis=0) for i, s in who])
              for k, v in raw.items()}
    pd.DataFrame([[NAMES[k], i + 1, s, *person[k][j]] for k in NAMES for j, (i, s) in enumerate(who)],
                 columns=['Loss', 'Fold', 'Subject', *COLS[:5]]).to_csv(f'{results}/per_subject.csv', index=False)

    # p-values: paired Wilcoxon over people, Holm over the 4 tests.
    tests, used = [], {}
    for k in list(NAMES)[1:]:
        for m in (0, 2):                                # Dice and HD (IoU and F1 follow Dice)
            d = person[k][:, m] - person['dice'][:, m]
            d = d[~np.isnan(d)]                         # HD is undefined if nothing was predicted
            used[k, COLS[m]] = len(d)
            tests.append([k, COLS[m], d.mean(), wilcoxon(d).pvalue if np.any(d) else 1.0])
    order, high = np.argsort([t[3] for t in tests]), 0.0
    for rank, i in enumerate(order):
        high = max(high, min(1.0, (len(tests) - rank) * tests[i][3]))
        tests[i].append(high)
    stats = pd.DataFrame(tests, columns=['Loss', 'Metric', 'Mean difference', 'p', 'p Holm'])
    stats['Significant'] = np.where(stats['p Holm'] < 0.05, 'YES', 'NO')
    stats['People used'] = [used[t[0], t[1]] for t in tests]
    stats['Loss'] = stats['Loss'].map(NAMES)
    stats.to_csv(f'{results}/p_values.csv', index=False)
    holm = {(t[0], t[1]): f'{t[4]:.3f}' for t in tests}

    ablation = pd.DataFrame([{'Loss': NAMES[k], 'Dice': ms(person[k], 0, 4), 'IoU': ms(person[k], 1, 4), 'F1': ms(person[k], 0, 4),
                              'HD (px)': ms(person[k], 2, 2), 'p Dice (Holm)': holm.get((k, 'Dice'), '-'),
                              'p HD (Holm)': holm.get((k, 'HD'), '-')} for k in NAMES])
    boundary = pd.DataFrame([{'Loss': NAMES[k], 'HD (px)': ms(person[k], 2, 2), 'HD95 (px)': ms(person[k], 3, 2),
                              'ASSD (px)': ms(person[k], 4, 2), 'Empty predictions':
                              int(sum(np.isnan(v[:, 2]).sum() for v in raw[k]))} for k in NAMES])
    for title, t, f in (('ABLATION', ablation, 'ablation_table'), ('BOUNDARY', boundary, 'boundary_table')):
        print('\n' + title); print(t.to_string(index=False))
        t.to_csv(f'{results}/{f}.csv', index=False)
        fig, ax = plt.subplots(figsize=(12, 2)); ax.axis('off')
        q = ax.table(cellText=t.values, colLabels=t.columns, loc='center', cellLoc='center')
        q.auto_set_font_size(False); q.set_fontsize(9); q.scale(1, 1.6)
        plt.savefig(f'{results}/{f}.png', dpi=300, bbox_inches='tight'); plt.close()
    print('\nP-VALUES (n =', len(who), 'people)'); print(stats.to_string(index=False))

    # Confusion matrices: all test pixels, all folds, as % of each true class.
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, k in zip(ax, NAMES):
        tp, fp, fn, tn = np.concatenate(raw[k])[:, 5:].sum(0)
        c = np.array([[tn / (tn + fp), fp / (tn + fp)], [fn / (fn + tp), tp / (fn + tp)]]) * 100
        a.imshow(c, cmap='Blues', vmin=0, vmax=100)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f'{c[i, j]:.2f}%', ha='center', va='center',
                       color='white' if c[i, j] > 50 else 'black')
        a.set_xticks([0, 1], ['Background', 'Ventricle']); a.set_yticks([0, 1], ['Background', 'Ventricle'])
        a.set_xlabel('Predicted'); a.set_ylabel('True'); a.set_title(NAMES[k])
    plt.tight_layout(); plt.savefig(f'{results}/confusion_matrices.png', dpi=300); plt.close()

    # Training curves: line = mean of 5 folds, shade = lowest to highest fold.
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
    for k in NAMES:
        h = np.array([json.load(open(f'{weights}/{k}_fold{i + 1}/history.json')) for i in range(len(folds))])
        for j in (0, 1):
            e = np.arange(1, h.shape[1] + 1)
            ax[j].plot(e, h[:, :, j].mean(0), label=NAMES[k])
            ax[j].fill_between(e, h[:, :, j].min(0), h[:, :, j].max(0), alpha=0.2)
    for a, title in zip(ax, ('Training loss', 'Validation Dice')):
        a.set_title(title); a.set_xlabel('Epoch'); a.legend()
    plt.tight_layout(); plt.savefig(f'{results}/training_curves.png', dpi=300); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--processed", default="data/processed")
    ap.add_argument("--weights", default="weights")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    main(a.processed, a.weights, a.results)
