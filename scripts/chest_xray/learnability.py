"""Learnability of every NIH finding, merge and disease pair on the official patient split.

Usage: learnability.py RESOLUTION SEEDS
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import GROUPS, RESULTS, fit_predict, gpu_cache, member, nih_table

RESOLUTION, SEEDS = int(sys.argv[1]), int(sys.argv[2])
#: Disease-vs-disease problems as (positive findings, negative findings); images carrying both are left out.
PAIRS = [(['Cardiomegaly'], ['Effusion']),
         (['Edema'], ['Consolidation', 'Pneumonia']),
         (['Consolidation', 'Pneumonia'], ['Atelectasis']),
         (['Pleural Thickening'], ['Effusion']),
         (['Nodule', 'Mass'], ['Consolidation', 'Infiltration', 'Pneumonia']),
         (['Fibrosis'], ['Edema'])]

table, root = nih_table()
X = gpu_cache(root, RESOLUTION)
test, ap, healthy = (table[c].to_numpy() for c in ('test', 'ap', 'No Finding'))
healthy = healthy == 1


def auc_within(y, p, mask):
    return roc_auc_score(y[mask], p[mask])


records = []
Y = np.column_stack([member(table, g) for g in GROUPS.values()])
train_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
for seed in range(SEEDS):
    prob = fit_predict(X, train_rows, Y[train_rows], test_rows, seed)
    for j, name in enumerate(GROUPS):
        y, p = Y[test, j], prob[:, j]
        or_healthy = y | healthy[test]
        records.append(dict(
            kind='vs rest', setup=name, seed=seed, train_pos=int(Y[~test, j].sum()), test_pos=int(y.sum()),
            auc=roc_auc_score(y, p), ap=average_precision_score(y, p),
            auc_pa=auc_within(y, p, ~ap[test]), auc_ap=auc_within(y, p, ap[test]),
            auc_healthy=auc_within(y, p, or_healthy), auc_healthy_pa=auc_within(y, p, or_healthy & ~ap[test])))
    print('all findings, seed', seed, flush=True)

for positive, negative in PAIRS:
    in_positive, in_negative = member(table, positive), member(table, negative)
    keep, y = in_positive ^ in_negative, in_positive
    train_rows, test_rows = np.flatnonzero(keep & ~test), np.flatnonzero(keep & test)
    for seed in range(SEEDS):
        p = fit_predict(X, train_rows, y[train_rows, None], test_rows, seed)[:, 0]
        truth, view = y[test_rows], ap[test_rows]
        records.append(dict(
            kind='pair', setup=f'{" or ".join(positive)} vs {" or ".join(negative)}', seed=seed,
            train_pos=int(y[train_rows].sum()), test_pos=int(truth.sum()), test_neg=int((~truth).sum()),
            auc=roc_auc_score(truth, p), ap=average_precision_score(truth, p),
            auc_pa=auc_within(truth, p, ~view), auc_ap=auc_within(truth, p, view),
            auc_view=max(roc_auc_score(truth, view), roc_auc_score(truth, ~view))))
    print(positive, 'vs', negative, flush=True)

out = pd.DataFrame(records)
out.to_csv(RESULTS / f'learnability_{RESOLUTION}px.csv', index=False)
pd.set_option('display.width', 250)
print(out.drop(columns='seed').groupby(['kind', 'setup'], sort=False).mean().round(3).to_string())
