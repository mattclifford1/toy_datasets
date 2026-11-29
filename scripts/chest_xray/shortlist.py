"""The shortlisted NIH binary problems as the loader builds them: first image per patient, random 70/30 splits."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from common import FINDINGS, RESULTS, cached_pixels, fit_predict, gpu_cache, nih_table, problem_rows

SEEDS = 3
PROBLEMS = {
    'Cardiomegaly vs rest, all views': dict(positive='Cardiomegaly', view=None),
    'Cardiomegaly vs rest, PA': dict(positive='Cardiomegaly', view='PA'),
    'Cardiomegaly vs No Finding, PA': dict(positive='Cardiomegaly', negative='No Finding', view='PA'),
    'Effusion vs rest, PA': dict(positive='Effusion', view='PA'),
    'Effusion vs No Finding, PA': dict(positive='Effusion', negative='No Finding', view='PA'),
    'Heart-failure pattern vs No Finding, PA': dict(positive=['Cardiomegaly', 'Edema', 'Effusion'], negative='No Finding', view='PA'),
    'Pleural disease vs No Finding, PA': dict(positive=['Effusion', 'Pleural Thickening'], negative='No Finding', view='PA'),
    'Edema vs No Finding, AP': dict(positive='Edema', negative='No Finding', view='AP'),
    'Mass vs No Finding, PA': dict(positive='Mass', negative='No Finding', view='PA'),
    'Nodule or mass vs No Finding, PA': dict(positive=['Nodule', 'Mass'], negative='No Finding', view='PA'),
    'Cardiomegaly vs Effusion, PA': dict(positive='Cardiomegaly', negative='Effusion', view='PA'),
    'Any finding vs No Finding, PA': dict(positive=FINDINGS, view='PA'),
}

table, root = nih_table()
X = gpu_cache(root, 64)
pixels = cached_pixels(root, 64)
records = []
for name, options in PROBLEMS.items():
    rows, y = problem_rows(table, **options)
    flat = pixels[rows].astype(np.float32) / 255
    for seed in range(SEEDS):
        train, test = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=seed)
        cnn = fit_predict(X, rows[train], y[train, None], rows[test], seed, epochs=30, batch=128)[:, 0]
        pca = PCA(64, random_state=seed).fit(flat[train])
        z, z_test = pca.transform(flat[train]), pca.transform(flat[test])
        linear = LogisticRegression(max_iter=500, class_weight='balanced').fit(z / z.std(0), y[train])
        linear = linear.predict_proba(z_test / z.std(0))[:, 1]
        records.append(dict(setup=name, seed=seed, positives=int(y.sum()), negatives=int((1 - y).sum()),
                            cnn_auc=roc_auc_score(y[test], cnn), cnn_ap=average_precision_score(y[test], cnn),
                            linear_auc=roc_auc_score(y[test], linear), linear_ap=average_precision_score(y[test], linear)))
    print(name, flush=True)

out = pd.DataFrame(records)
out.to_csv(RESULTS / 'shortlist.csv', index=False)
pd.set_option('display.width', 250)
print(out.drop(columns='seed').groupby('setup', sort=False).mean().round(3).to_string())
