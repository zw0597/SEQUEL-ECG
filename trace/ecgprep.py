"""Common ECG standardisation shared by every dataset.
Output: float32 array (12, 1000): 100 Hz, 10 s, leads I II III aVR aVL aVF V1-V6, mV, 0.5 Hz high-pass."""
import numpy as np
from fractions import Fraction
from scipy.signal import resample_poly, butter, sosfiltfilt

LEADS = ['I', 'II', 'III', 'AVR', 'AVL', 'AVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6']
FS = 100
T = 1000
_SOS = butter(2, 0.5, btype='highpass', fs=FS, output='sos')


def lead_index(names):
    """map a list of lead names to standard indices (None if unknown)"""
    out = []
    for n in names:
        n = n.strip().upper().replace('-', '')
        out.append(LEADS.index(n) if n in LEADS else None)
    return out


def standardize(x, fs, names=None, length_s=10.0, center=True):
    """x: (n_leads, n_samples) in mV. Returns (12, T) float32 and a 12-bool mask of present leads."""
    x = np.asarray(x, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    if fs != FS:
        fr = Fraction(FS, int(round(fs))).limit_denominator(1000)
        x = resample_poly(x, fr.numerator, fr.denominator, axis=1)
    if x.shape[1] > 30:
        x = sosfiltfilt(_SOS, x, axis=1)
    n = int(round(length_s * FS))
    if x.shape[1] >= n:
        s = (x.shape[1] - n) // 2 if center else 0
        x = x[:, s:s + n]
    else:
        x = np.pad(x, ((0, 0), (0, n - x.shape[1])))
    out = np.zeros((12, n), np.float32)
    mask = np.zeros(12, bool)
    idx = range(x.shape[0]) if names is None else lead_index(names)
    for i, j in enumerate(idx):
        if j is None:
            continue
        out[j] = x[i]
        mask[j] = np.abs(x[i]).max() > 1e-4
    return np.clip(out, -20, 20), mask
