"""How two NIH binary problems degrade as the training minority shrinks, with and without random oversampling."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from common import RESULTS, fit_predict, gpu_cache, nih_table, problem_rows

SEEDS, STEPS, BATCH = 3, 2000, 128
MINORITY = [25, 50, 100, 200, None]
PROBLEMS = {
    'Cardiomegaly vs No Finding, PA': dict(positive='Cardiomegaly', negative='No Finding', view='PA'),
    'Effusion vs No Finding, PA': dict(positive='Effusion', negative='No Finding', view='PA'),
}

table, root = nih_table()
X = gpu_cache(root, 64)
records = []
for name, options in PROBLEMS.items():
    rows, y = problem_rows(table, **options)
    for seed in range(SEEDS):
        train, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
        rng = np.random.default_rng(seed)
        positives, negatives = train[y[train] == 1], train[y[train] == 0]
        for k in MINORITY:
            kept = positives if k is None else rng.choice(positives, k, replace=False)
            samples = {'natural': np.concatenate([negatives, kept]),
                       'oversampled': np.concatenate([negatives, rng.choice(kept, len(negatives))])}
            for method, index in samples.items():
                p = fit_predict(X, rows[index], y[index, None], rows[test], seed, batch=BATCH, steps=STEPS)[:, 0]
                predicted, truth = p > 0.5, y[test] == 1
                recall, specificity = predicted[truth].mean(), (~predicted[~truth]).mean()
                records.append(dict(problem=name, seed=seed, minority=len(kept), ratio=len(negatives) / len(kept),
                                    method=method, auc=roc_auc_score(truth, p), ap=average_precision_score(truth, p),
                                    recall=recall, specificity=specificity, balanced_accuracy=(recall + specificity) / 2))
        print(name, seed, flush=True)

out = pd.DataFrame(records)
out.to_csv(RESULTS / 'minority_curve.csv', index=False)
print(out.groupby(['problem', 'minority', 'method'], sort=False).mean().drop(columns='seed').round(3).to_string())
