"""Generate the three report figures from the same out-of-fold predictions."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
from scipy.signal import periodogram
from sklearn.metrics import confusion_matrix

TEAL, RUST, NAVY = '#007568', '#b54d20', '#153450'


def save(fig, target):
    fig.savefig(target, dpi=200, facecolor='white')
    plt.close(fig)


def plot(x, meta, fs, scores, predictions, out):
    plt.rcParams.update({'font.size': 10, 'text.color': NAVY, 'axes.labelcolor': NAVY,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#9eafbc',
                         'ytick.color': NAVY, 'xtick.color': NAVY})
    y = (meta.label == 1).to_numpy(int)
    a = x - x.mean(axis=1, keepdims=True)
    f, p = periodogram(a, fs, window='hann', detrend=False)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.25), layout='constrained')
    for k, label, color in [(1, 'Seizure', RUST), (0, 'Non-seizure', TEAL)]:
        rows = a[y == k]
        scale = rows.std(axis=1)
        j = np.argmin(np.abs(scale - np.median(scale)))
        axs[0].plot(np.arange(x.shape[1])/fs, rows[j], color=color, lw=1.2, label=label)
        mask = (f > 0) & (f < 40)
        axs[1].plot(f[mask], 10*np.log10(np.median(p[y == k], axis=0)[mask]),
                    color=color, lw=2)
    for ax in axs:
        ax.grid(axis='y', alpha=.21)
    axs[0].set(xlabel='Time (s)', ylabel='Centered amplitude (a.u.)', xlim=(0, 1.03))
    axs[0].legend(frameon=False, ncol=2, loc='upper center', fontsize=9)
    axs[0].margins(y=.21)
    axs[1].set(xlabel='Frequency (Hz)', ylabel='Median PSD (dB re 1 a.u.²/Hz)')
    save(fig, out/'signals.png')

    fig, ax = plt.subplots(figsize=(8.6, 2.65), layout='constrained')
    for model, color, marker, off in [('SVM', NAVY, 'o', -.065), ('RF', TEAL, 's', .065)]:
        vals = scores.loc[scores.model == model, 'f1'].to_numpy()
        ax.plot(np.arange(3)+off, vals, marker=marker, color=color, lw=2, ms=7, label=model)
        for i, v in enumerate(vals):
            ax.annotate(f'{v:.2%}', (i+off, v), xytext=(0, 10 if model=='RF' else -16),
                        textcoords='offset points', color=color, ha='center', weight='bold')
    ax.set(xticks=range(3), xticklabels=['Time', 'Time + FFT', 'Time + FFT + wavelets'],
           ylabel='Seizure F1', ylim=(.915, .953), xlim=(-.27, 2.32))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, ncol=2, loc='upper left')
    save(fig, out/'comparison.png')

    fig, axs = plt.subplots(1, 2, figsize=(8, 3), layout='constrained')
    for ax, model in zip(axs, ['SVM', 'RF']):
        cm = confusion_matrix(y, predictions[model+' / All'])
        frac = cm/cm.sum(axis=1, keepdims=True)
        ax.imshow(frac, cmap='Blues', vmin=0, vmax=1, aspect='auto')
        for i, j in np.ndindex(2, 2):
            ax.text(j, i, f'{cm[i,j]:,}\n{frac[i,j]:.1%}', ha='center', va='center',
                    color='white' if i == j else NAVY, weight='bold', fontsize=12)
        names = ['Non-seizure', 'Seizure']
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=names, yticklabels=names,
               xlabel='Predicted', ylabel='Actual', title=model+'  /  all features')
        ax.tick_params(length=0)
    save(fig, out/'confusion.png')
