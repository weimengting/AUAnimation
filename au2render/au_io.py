"""Read / write AU sequences: (T, 12) intensities (0..5) per frame, columns in DISFA order
1 2 4 5 6 9 12 15 17 20 25 26.

Formats
  .csv / .txt  one row per frame. With a header row, columns are matched by AU number
               ("AU6", "AU06", "au6" or "6"); AUs that are not listed are 0, e.g.
                   AU6,AU12
                   0.0,0.0
                   1.5,2.0
               Without a header: 12 columns in DISFA order.
  .pt / .npy   (T, 12) array (torch.save / np.save); column order given by `order` (default DISFA).
"""
import re

import numpy as np

DISFA_AUS = [1, 2, 4, 5, 6, 9, 12, 15, 17, 20, 25, 26]
SUFFIXES = ('.csv', '.txt', '.pt', '.npy')


def _au_number(name):
    m = re.fullmatch(r'\s*(?:au)?\s*0*(\d+)\s*', str(name), re.I)
    if not m:
        raise ValueError(f'column "{name}" is not an AU (use e.g. AU6 or 6)')
    return int(m.group(1))


def load_au(path, order=DISFA_AUS):
    """Returns a float32 (T, 12) array in DISFA order."""
    p = str(path).lower()
    if p.endswith(('.csv', '.txt')):
        with open(path) as f:
            lines = [ln.strip() for ln in f if ln.strip() and not ln.lstrip().startswith('#')]
        sep = ',' if ',' in lines[0] else None
        first = lines[0].split(sep)
        try:
            [float(v) for v in first]
            header = None
        except ValueError:
            header = [_au_number(v) for v in first]
            lines = lines[1:]
        rows = np.array([[float(v) for v in ln.split(sep)] for ln in lines], np.float32)
        if header is None:
            if rows.shape[1] != 12:
                raise ValueError(f'{path}: {rows.shape[1]} columns without a header; need 12 (DISFA order) '
                                 'or a header row like AU6,AU12')
            return rows
        out = np.zeros((len(rows), 12), np.float32)
        for j, au in enumerate(header):
            if au not in DISFA_AUS:
                raise ValueError(f'{path}: AU{au} is not one of {DISFA_AUS}')
            out[:, DISFA_AUS.index(au)] = rows[:, j]
        return out
    if p.endswith('.npy'):
        a = np.load(path).astype(np.float32)
    elif p.endswith('.pt'):
        import torch
        a = torch.load(path, map_location='cpu', weights_only=True)
        a = (a.float().numpy() if hasattr(a, 'numpy') else np.asarray(a, np.float32))
    else:
        raise ValueError(f'{path}: unknown AU sequence format (use {SUFFIXES})')
    order = [int(x) for x in order]
    if a.ndim != 2 or a.shape[1] != len(order):
        raise ValueError(f'{path}: expected (T, {len(order)}), got {a.shape}')
    return a[:, [order.index(au) for au in DISFA_AUS]]


def save_au_csv(path, a, only_used=True, fmt='%.3f'):
    """a: (T, 12) in DISFA order. only_used: write only the columns that are not all zero."""
    a = np.asarray(a, np.float32)
    cols = [j for j in range(12) if not only_used or np.abs(a[:, j]).max() > 0] or list(range(12))
    with open(path, 'w') as f:
        f.write(','.join(f'AU{DISFA_AUS[j]}' for j in cols) + '\n')
        for row in a[:, cols]:
            f.write(','.join(fmt % v for v in row) + '\n')
