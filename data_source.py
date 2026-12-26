"""Fetch the specified Kaggle CSV. An optional audit matches every sample to Bonn."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
URL = "https://www.kaggle.com/api/v1/datasets/download/harunshimanto/epileptic-seizure-recognition"
MIRROR = "https://codeload.github.com/RYH2077/EEG-Epilepsy-Datasets/zip/185859ab48bc701c9a10f6bb2b5f76d8e28e4003"
DIGEST = '5ac55c71de5df20d2f47c39300c5b61df18ac5d1c40315e586310b794c32a98b'


def fetch(name, url):
    DATA.mkdir(exist_ok=True)
    path = DATA / name
    if not path.exists():
        print('Downloading', name, flush=True)
        with urlopen(url, timeout=90) as response:
            payload = response.read()
        with ZipFile(BytesIO(payload)) as archive:
            if archive.testzip():
                raise ValueError('ZIP integrity check failed')
        path.write_bytes(payload)
    return path


def load_data():
    with ZipFile(fetch('kaggle.zip', URL)) as archive:
        buf = archive.read('Epileptic Seizure Recognition.csv')
    if sha256(buf).hexdigest() != DIGEST:
        raise ValueError('CSV changed. Check version and row identifiers before proceeding.')
    df = pd.read_csv(BytesIO(buf))
    x = df[[f'X{i}' for i in range(1, 179)]].to_numpy(dtype=np.float64)
    assert x.shape == (11500, 178) and np.isfinite(x).all()
    assert df.Unnamed.is_unique and df.y.value_counts().to_dict() == dict.fromkeys(range(1, 6), 2300)
    # The portion after the first dot identifies the source series. It encodes
    # the class indirectly, so it is ONLY used for grouping, never as a feature.
    ids = df.Unnamed.str.split('.', n=1, expand=True)
    meta = pd.DataFrame({'id': df.Unnamed, 'group': ids[1],
                         'window': ids[0].str[1:].astype(int), 'label': df.y})
    grouped = meta.groupby('group')
    assert grouped.ngroups == 500 and (grouped.label.nunique() == 1).all()
    assert (grouped.window.nunique() == 23).all() and meta.window.between(1, 23).all()
    return x, meta


def audit():
    x, meta = load_data()
    with ZipFile(fetch('mirror.zip', MIRROR)) as outer:
        inner = outer.read(next(n for n in outer.namelist() if n.endswith('Bonn EEG dataset.zip')))
    matches = {}
    with ZipFile(BytesIO(inner)) as z:
        for n in z.namelist():
            if not n.lower().endswith('.txt'):
                continue
            a = np.fromstring(z.read(n).decode(), sep=' ', dtype=np.float64)
            assert len(a) >= 23 * 178
            for i, row in enumerate(a[:4094].reshape(23, 178)):
                matches[row.tobytes()] = (Path(n).stem.upper(), i+1)
    pairs = [matches[row.tobytes()] for row in x]
    assert len(set(pairs)) == len(matches) == 11500
    meta['source'], positions = zip(*pairs)
    assert np.array_equal(meta.window, positions)
    assert all(s[0] == 'SFNOZ'[y-1] for s, y in zip(meta.source, meta.label))
    assert meta.source.nunique() == 500 and meta.groupby('group').source.nunique().max() == 1
    print('All 11,500 windows matched exactly, with 500 one-to-one source groups.')
    meta.to_csv(DATA/'source_audit.csv', index=False)


if __name__ == '__main__':
    audit()
