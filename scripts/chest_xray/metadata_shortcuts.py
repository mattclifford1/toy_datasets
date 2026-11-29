"""How well view, age, sex and follow-up number alone predict each NIH finding and merge, without the image."""
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from common import GROUPS, RESULTS, member, nih_table

table, _ = nih_table()
test, ap = table['test'].to_numpy(), table['ap'].to_numpy()
metadata = table[['ap', 'age', 'male', 'followup']].to_numpy().astype(float)
records = []
for name, findings in GROUPS.items():
    y = member(table, findings)
    model = HistGradientBoostingClassifier(max_iter=150, random_state=0).fit(metadata[~test], y[~test])
    score = model.predict_proba(metadata)[:, 1]
    view = roc_auc_score(y[test], ap[test])
    records.append(dict(setup=name, auc_view=max(view, 1 - view), auc_metadata=roc_auc_score(y[test], score[test]),
                        auc_metadata_pa=roc_auc_score(y[test & ~ap], score[test & ~ap])))
out = pd.DataFrame(records)
out.to_csv(RESULTS / 'metadata_shortcuts.csv', index=False)
print(out.round(3).to_string(index=False))
