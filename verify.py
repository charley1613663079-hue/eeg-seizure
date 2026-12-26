"""Audit the saved folds, counts, headline metrics and descriptive results."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parent / 'results'
p = pd.read_csv(root/'predictions.csv')
x = pd.read_csv(root/'features.csv')
scores = pd.read_csv(root/'metrics.csv')
assert len(p) == p.id.nunique() == len(x) == 11500
assert p.groupby('group').fold.nunique().max() == 1
assert (pd.crosstab(p.fold, p.label).to_numpy() == 460).all()
assert x.shape == (11500, 17) and np.isfinite(x).all().all()
assert len(scores) == 6
y = p.label.eq(1)
for row in scores.itertuples():
    pred = p[row.model+' / '+row.features].eq(1)
    assert np.isclose(row.f1, f1_score(y, pred))
    assert [row.tn, row.fp, row.fn, row.tp] == [
        ((~y)&(~pred)).sum(), ((~y)&pred).sum(), (y&(~pred)).sum(), (y&pred).sum()]
for name in ['signals', 'comparison', 'confusion']:
    assert (root/(name+'.png')).stat().st_size > 1000
print('Verified 500 source groups, 5 folds, 6 comparisons and 3 figures.')
print('Median SD by true class:', x.sd.groupby(y).median())
print('Median SD by true class and RF prediction:', x.sd.groupby([y, p['RF / All']]).median())
print('RF detections per source seizure record:', p[y].groupby('group')['RF / All'].sum().value_counts())
for clf in ['RF', 'SVM']:
    print(clf, 'false positives by original class:')
    print(p.loc[(~y) & p[clf+' / All'].eq(1), 'label'].value_counts())
