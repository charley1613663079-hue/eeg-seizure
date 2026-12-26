"""Record-disjoint EEG experiment. All paths are relative to this script."""
import numpy as np
import pandas as pd
import pywt
from scipy import signal, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_source import ROOT, load_data

FS, SEED = 173.61, 2026
OUT = ROOT / 'results'
SETS = {'Time': 6, 'Time + FFT': 12, 'All': 17}
BANDS = [1, 4, 8, 13, 30, 40]


def features(x):
    # Center each short window separately. Preserve its amplitude.
    a = x - x.mean(axis=1, keepdims=True)
    sd = a.std(axis=1)
    diff = np.diff(a, axis=1)
    time = [sd, np.ptp(a, axis=1), np.abs(diff).mean(axis=1),
            np.mean(a[:, 1:] * a[:, :-1] < 0, axis=1),
            stats.skew(a, axis=1), stats.kurtosis(a, axis=1)]
    names = ['sd', 'range', 'mean_abs_diff', 'crossing_rate', 'skew', 'excess_kurtosis']
    f, p = signal.periodogram(a, FS, window='hann', detrend=False, axis=1)
    mask = (f >= 1) & (f < 40)
    total = p[:, mask].sum(axis=1)
    freq = []
    for low, high in zip(BANDS, BANDS[1:]):
        freq.append(p[:, (f >= low) & (f < high)].sum(axis=1) / total)
        names.append(f'power_{low}_{high}')
    freq.append((p[:, mask] @ f[mask]) / total)
    names.append('centroid')
    coeff = pywt.wavedec(a, 'db4', mode='symmetric', level=4, axis=1)
    energy = np.stack([np.sum(c**2, axis=1) for c in coeff])
    wave = energy / energy.sum(axis=0)
    names += ['A4', 'D4', 'D3', 'D2', 'D1']
    values = np.column_stack(time + freq + list(wave))
    assert np.isfinite(values).all() and values.shape[1] == 17
    assert np.allclose(values[:, 6:11].sum(axis=1), 1)
    assert np.allclose(values[:, 12:].sum(axis=1), 1)
    return pd.DataFrame(values, columns=names)


def assign_folds(meta):
    records = meta.groupby('group', sort=True).label.first()
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    folds = np.zeros(len(meta), int)
    for i, (_, test) in enumerate(cv.split(records.index, records), 1):
        mask = meta.group.isin(records.index[test])
        assert mask.sum() == 2300 and (meta.label[mask].value_counts() == 460).all()
        assert not set(meta.group[mask]) & set(meta.group[~mask])
        folds[mask] = i
    assert folds.min() == 1
    return folds


def metrics(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary')
    return dict(accuracy=accuracy_score(y, pred), precision=precision, recall=recall,
                specificity=tn/(tn+fp), f1=f1, tn=tn, fp=fp, fn=fn, tp=tp)


def paired_bootstrap(meta, pred):
    """Stratified record bootstrap of pooled OOF predictions, without refitting."""
    rec = meta.groupby('group', sort=True).label.first()
    rng = np.random.default_rng(SEED)
    indices = np.hstack([rng.choice(np.flatnonzero(rec == k), (2000, 100))
                          for k in range(1, 6)])
    out = []
    for model in ['SVM', 'RF']:
        draws = {}
        for variant in SETS:
            sums = pd.Series(pred[model+' / '+variant]).groupby(meta.group).sum()
            assert sums.index.equals(rec.index)
            tp = sums.to_numpy()[indices[:, :100]].sum(axis=1)
            positive = sums.to_numpy()[indices].sum(axis=1)
            draws[variant] = 2 * tp / (2300 + positive)
        for start, end in [('Time', 'Time + FFT'), ('Time + FFT', 'All'), ('Time', 'All')]:
            lo, hi = np.percentile(draws[end]-draws[start], [2.5, 97.5])
            out.append(dict(model=model, start=start, end=end, lower=lo, upper=hi))
    return pd.DataFrame(out)


def main():
    OUT.mkdir(exist_ok=True)
    x, meta = load_data()
    y = (meta.label == 1).to_numpy(int)
    folds = assign_folds(meta)
    feat = features(x)
    pooled, by_fold, predictions = [], [], {}
    for model in ['SVM', 'RF']:
        for variant, n in SETS.items():
            a = feat.iloc[:, :n].to_numpy()
            pred = np.full(len(meta), -1)
            for i in range(1, 6):
                test = folds == i
                if model == 'SVM':
                    clf = make_pipeline(StandardScaler(), SVC(C=1, kernel='rbf', gamma='scale'))
                else:
                    clf = RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=4)
                clf.fit(a[~test], y[~test])
                pred[test] = clf.predict(a[test])
                by_fold.append(dict(model=model, features=variant, fold=i, **metrics(y[test], pred[test])))
            assert set(pred) == {0, 1}
            predictions[model+' / '+variant] = pred
            pooled.append(dict(model=model, features=variant, **metrics(y, pred)))
            print(pooled[-1], flush=True)
    summary = pd.DataFrame(pooled)
    summary.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(by_fold).to_csv(OUT/'fold_metrics.csv', index=False)
    paired_bootstrap(meta, predictions).to_csv(OUT/'paired_intervals.csv', index=False)
    pd.concat([meta.assign(fold=folds), pd.DataFrame(predictions)], axis=1).to_csv(
        OUT/'predictions.csv', index=False)
    feat.to_csv(OUT/'features.csv', index=False)
    from figures import plot
    plot(x, meta, FS, summary, predictions, OUT)


if __name__ == '__main__':
    main()
