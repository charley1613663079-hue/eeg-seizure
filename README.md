# EEG seizure recognition with time, spectral and wavelet features

Do spectral power and wavelet energy improve seizure-window F1 beyond six time-domain measures? On the [Kaggle EEG dataset](https://www.kaggle.com/datasets/harunshimanto/epileptic-seizure-recognition), adding both feature families increased random forest F1 from 92.57% to 94.51%. All 23 windows from each source recording stay in the same fold.

![Seizure F1 by classifier and feature set](results/comparison.png)

## Run from the repository root

Tested with CPython 3.12 on Windows 64-bit. No GPU required. The dependency file pins the tested versions. On Windows PowerShell, run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe verify.py
```

On Linux or macOS, use `python3.12 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Training uses four CPU workers for the forest. Run from a writable directory. A successful check prints "Verified 500 source groups, 5 folds, 6 comparisons and 3 figures."

### Data and provenance

- The first run downloads the [original Kaggle ZIP](https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition) to `data/kaggle.zip`. For offline training, put the same unmodified ZIP there beforehand. If the download returns an HTML login page, use the dataset page's Download button. The archive must contain `Epileptic Seizure Recognition.csv`. The loader checks the CSV SHA-256 and stops if its contents changed.
- Optional independent audit: run `.\.venv\Scripts\python.exe data_source.py`. It reads the Bonn archive from a [pinned mirror](https://github.com/RYH2077/EEG-Epilepsy-Datasets/tree/185859ab48bc701c9a10f6bb2b5f76d8e28e4003) and matches all 178 values per window to the source samples. Offline alternative: save the [repository ZIP](https://codeload.github.com/RYH2077/EEG-Epilepsy-Datasets/zip/185859ab48bc701c9a10f6bb2b5f76d8e28e4003) as `data/mirror.zip`. Only the nested Bonn ZIP is read. The audit writes `data/source_audit.csv`. No raw datasets are redistributed.
- Each suffix after the first dot in the row ID identifies one source series. All 500 suffixes matched distinct records with 23 ordered windows each. IDs and labels are excluded from the feature matrix. Label 1 is seizure, 2–5 are non-seizure. A window lasts about 1.025 s at 173.61 Hz.

## Experimental design

`run.py` centers each window independently. The six time measures are standard deviation, range, mean absolute first difference, strict sign-change rate, skewness and excess kurtosis. The six spectral measures use a Hann-windowed periodogram, relative power in five adjacent intervals with edges 1, 4, 8, 13, 30 and 40 Hz, and a 1–40 Hz centroid. Intervals exclude their upper edge. Five additional features are normalized db4 coefficient energies (A4, D4 to D1) with symmetric extension.

A five-fold stratified split of the 500 records uses seed 2026. Each test fold holds 20 records from each original class. The RBF SVM uses training-fold standardization, C=1 and gamma=scale. The forest uses 200 trees and seed 2026. No hyperparameter tuning, oversampling or threshold optimization is applied. Scores below pool the held-out predictions for every window.

| Model | Features | Accuracy | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|
| SVM | Time | 97.00% | 93.81% | 91.00% | 92.39% |
| SVM | Time + FFT | 97.45% | 95.43% | 91.65% | 93.50% |
| SVM | All | 97.79% | 96.42% | 92.39% | 94.36% |
| RF | Time | 97.06% | 93.60% | 91.57% | 92.57% |
| RF | Time + FFT | 97.64% | 95.03% | 93.09% | 94.05% |
| RF | All | 97.83% | 95.43% | 93.61% | 94.51% |

![Confusion matrices](results/confusion.png)

## Outputs

- `results/metrics.csv`, `fold_metrics.csv` and `paired_intervals.csv` give pooled scores, fold scores and paired percentile intervals for changes in F1. The 2,000 bootstrap draws resample records within each original label, holding predictions fixed.
- `figures.py` generates `signals.png`, `comparison.png` and `confusion.png` in `results/`. The example waveforms, `features.csv` and `predictions.csv` stay local. Predictions are indexed by original row with the fold, group and six predicted labels. Feature rows follow the same order.
- `verify.py` checks group separation, fold counts, confusion counts, F1 and figures and prints the error analysis. Small numerical differences are possible across platforms.

## Scope and sources

The original data mix scalp and intracranial recordings. Patient identifiers are unavailable. These results measure discrimination of preselected windows from held-out records. They do not establish performance on unseen patients, detection of seizure onset, or suitability for clinical use.

R. G. Andrzejak, K. Lehnertz, F. Mormann, C. Rieke, P. David and C. E. Elger (2001). Indications of nonlinear deterministic and finite-dimensional structures in time series of brain electrical activity: Dependence on recording region and brain state. *Physical Review E* 64, 061907. [DOI](https://doi.org/10.1103/PhysRevE.64.061907) · [Authors' data notes](https://www.upf.edu/web/ntsa/downloads/-/asset_publisher/xvT6E4pczrBw/content/2001-indications-of-nonlinear-deterministic-and-finite-dimensional-structures-in-time-series-of-brain-electrical-activity-dependence-on-recording-regi).

The code and documentation were developed with AI assistance.
